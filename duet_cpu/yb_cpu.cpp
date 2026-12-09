// yb_cpu: CPU (OpenMP) port of the YarnBall solver core.
// Derived from YarnBall by Jerry Hsu (GPL-3.0), "Stable Cosserat Rods", SIGGRAPH 2025.
// The kernels in sim/iteration.cu, sim/cosserat.cu and sim/collision.cu are ported
// line for line; the GPU LBVH broadphase is replaced by a uniform hash grid, and the
// racy in-place GPU update is made an explicit Jacobi sweep (two passes).
// Feasibility spike only. License: GPL-3.0 (inherits YarnBall's).

#include "KittenEngine/includes/modules/Common.h"
namespace Kitten {}
namespace Kit = Kitten;
#include "KittenEngine/includes/modules/Rotor.h"
#include "hess3.h"
#include "resample.h"


#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <chrono>
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace glm;
using Kit::hess3;
using Rotor = Kitten::Rotor;

static constexpr int MAXC = 128, MAXCAND = 256;

enum : uint32_t { hasPrev = 1, hasNext = 2, hasNextOrientation = 4, fixOrientation = 8 };

struct Vertex {
	vec3 pos; float invMass;
	float lRest; float kStretch; int cid; uint32_t flags;
};

struct Params {
	vec3 gravity = vec3(0, -9.8f, 0);
	int numItr = 4;
	float maxH = 4e-4f;
	float damping = 0, drag = 0;
	float frictionCoeff = 0.1f, kCollision = 2e-4f, kFriction = 5.f;
	float radius, barrierThickness;
	float accelerationRatio = 1;
	float detectionScaler = 1.1f;
	int detectionPeriod = 4;
	int useStepSizeLimit = 1;
	float density = 1e-3f, kStretch = 1e-1f, kBend = 2e-7f;
	// Optional sphere collider (penalty), radius 0 = off
	vec3 sphereC = vec3(0); float sphereR = 0;
};

struct Sim {
	Params P;
	int N = 0;
	std::vector<Vertex> verts;
	std::vector<int> nx, pv; std::vector<float> rs;   // next / prev vertex (wrapped rings), per-vertex radius scale
	std::vector<Rotor> qs, qsTmp;
	std::vector<vec4> qRests;
	std::vector<vec3> dx, vels, lastVels, lastPos;
	std::vector<float> padding, maxStep;
	std::vector<int> numCols, cols;
	// Jacobi scratch
	std::vector<vec3> fA, fB; std::vector<hess3> HA, HB;
	float h = 0, lastH = 0, time = 0;
	float detectionRadius, scaledDetectionRadius, minSegLen = FLT_MAX, maxSegLen = 0;
	size_t stepCounter = 0;
	bool colOverflow = false;
	std::vector<int> cand, ncand; std::vector<vec3> posB; std::vector<float> padB; bool candValid = false, candOverflow = false; long long candTotal = 0, candSum = 0; int rebuilds = 0;
	// timing
	double tDetect = 0, tIter = 0, tOther = 0;
	long long totalCols = 0; int detects = 0;
};

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// ---------- loading ----------
struct BCCHeader {
	char sign[3]; unsigned char byteCount; char curveType[2]; char dimensions; char upDimension;
	uint64_t curveCount; uint64_t totalControlPointCount; char fileInfo[40];
};

static std::vector<bool> gClosed;
// Round E4: optional target shape (YB_TARGET, float32 xyz per vertex): a spring of YB_TARGET_K (1/s^2, times the vertex mass) pulls every free vertex toward it for the first
// YB_TARGET_FRAMES frames (full for the first half, then ramped to 0).  Collisions still act, so the yarn keeps its topology and only takes the target's shape where it can.
static int gRampFrames = 0; static std::vector<float> gL0, gL1;   // Round E8 rest-length ramp
static int gBendFrames = 0, gBendStart = 0; static float gBendTo = 1; static std::vector<vec4> gQ0; static std::vector<float> gBendMask;   // Round E8 rest-bend ramp toward straight
static std::vector<vec3> gTarget; static float gTargetK = 0;
static void loadBCC(Sim& s, const char* path, float scale, float segLen, std::vector<int>& curveStart) {
	FILE* f = fopen(path, "rb");
	if (!f) { perror(path); exit(1); }
	BCCHeader hd; fread(&hd, sizeof(hd), 1, f);
	if (hd.sign[0] != 'B' || hd.byteCount != 0x44) { fprintf(stderr, "bad bcc\n"); exit(1); }
	bool isPolyline = hd.curveType[0] == 'P' && hd.curveType[1] == 'L';
	std::vector<std::vector<vec3>> curves; std::vector<bool> closed;
	for (uint64_t i = 0; i < hd.curveCount; i++) {
		int np; fread(&np, sizeof(int), 1, f);
		bool c = np < 0; np = abs(np);
		std::vector<vec3> pts(np); fread(pts.data(), sizeof(vec3), np, f);
		for (auto& p : pts) p *= scale;
		if (!isPolyline && segLen > 0) pts = Resample::resampleCMR(pts, 1, pts.size() - 2, segLen);
		if (np < 3) continue;
		curves.push_back(pts); closed.push_back(c);
	}
	fclose(f);
	// Optional crop (env YB_CROP = fraction of the x/y extent kept around the centre):
	// keeps a small patch, cutting yarns where they leave the box (cut ends are open).
	if (getenv("YB_CROP")) {
		float fr = atof(getenv("YB_CROP"));
		vec3 lo(FLT_MAX), hi(-FLT_MAX);
		for (auto& c : curves) for (auto& p : c) { lo = min(lo, p); hi = max(hi, p); }
		vec3 mid = 0.5f * (lo + hi), half = 0.5f * fr * (hi - lo);
		std::vector<std::vector<vec3>> out; std::vector<bool> oc;
		for (auto& c : curves) {
			std::vector<vec3> cur;
			for (auto& p : c) {
				bool in = getenv("YB_TOPROWS") ? (p.y >= hi.y - fr * (hi.y - lo.y)) : (fabsf(p.x - mid.x) <= half.x && fabsf(p.y - mid.y) <= half.y);
				if (in) cur.push_back(p);
				else { if (cur.size() >= 4) { out.push_back(cur); oc.push_back(false); } cur.clear(); }
			}
			if (cur.size() >= 4) { out.push_back(cur); oc.push_back(false); }
		}
		curves.swap(out); closed.swap(oc);
	}
	int n = 0; for (auto& c : curves) n += c.size();
	s.N = n; s.verts.resize(n); s.nx.resize(n); s.pv.resize(n); s.rs.assign(n, 1.f);
	for (int i = 0; i < n; i++) { s.nx[i] = i + 1 < n ? i + 1 : -1; s.pv[i] = i - 1; }
	int off = 0;
	for (size_t i = 0; i < curves.size(); i++) {
		curveStart.push_back(off);
		auto& c = curves[i];
		for (size_t j = 0; j < c.size(); j++) {
			auto& v = s.verts[off + j];
			v.pos = c[j]; v.invMass = 1; v.lRest = 1; v.kStretch = 100; v.cid = -1; v.flags = hasNext;
		}
		s.verts[off + c.size() - 1].flags = 0;
		// closed ring = true wrapped rod (as in S's YarnBall fix c81ed05): last vertex's segment goes to the first vertex
		if (closed[i] && !getenv("YB_LEGACY_CLOSED")) { int l = off + c.size() - 1; s.verts[l].flags = hasNext; s.nx[l] = off; s.pv[off] = l; }
		else if (closed[i]) { s.verts[off].cid = off + c.size() - 1; s.verts[off + c.size() - 1].cid = off; }
		off += c.size();
	}
	curveStart.push_back(off); gClosed = closed;
}

static void configure(Sim& s) {
	auto& P = s.P; int n = s.N;
	s.qs.resize(n); s.qsTmp.resize(n); s.qRests.assign(n, vec4(0, 0, 0, 5));
	auto lastQ = Rotor::identity();
	for (int i = 0; i < n; i++) s.verts[i].flags &= ~(hasPrev | hasNextOrientation | fixOrientation);
	for (int i = 0; i < n; i++) if (s.verts[i].flags & hasNext) s.verts[s.nx[i]].flags |= hasPrev;
	for (int i = 0; i < n; i++) {
		auto& v = s.verts[i];
		bool hn = v.flags & hasNext;
		if (hn && (s.verts[s.nx[i]].flags & hasNext)) v.flags |= hasNextOrientation;
		if (!hn) v.flags |= fixOrientation;
	}
	for (int i = 0; i < n; i++) {
		auto& v = s.verts[i];
		v.lRest = 1.f / n;
		if (v.flags & hasNext) {
			vec3 seg0 = s.verts[s.nx[i]].pos - v.pos;
			v.lRest = length(seg0);
			auto qq = Rotor::fromTo(vec3(1, 0, 0), normalize(seg0));
			auto t = qq.inverse() * lastQ;
			t = Rotor(normalize(vec4(t.x, 0, 0, t.w)));
			lastQ = qq * t;
			s.maxSegLen = max(s.maxSegLen, v.lRest); s.minSegLen = min(s.minSegLen, v.lRest);
		}
		s.qs[i] = lastQ;
	}
	for (int i = 0; i < n; i++) {
		auto& v = s.verts[i];
		float mass = 0;
		if (v.flags & hasPrev) mass += s.verts[s.pv[i]].lRest;
		if (v.flags & hasNext) mass += v.lRest;
		mass *= 0.5f * P.density * s.rs[i] * s.rs[i];
		v.invMass = mass != 0 ? v.invMass / mass : 0;
	}
	for (int i = 0; i < n; i++) if (s.nx[i] >= 0) s.qRests[i] = length(s.qRests[i]) * (s.qs[i].inverse() * s.qs[s.nx[i]]).v;
	for (int i = 0; i < n; i++) s.verts[i].kStretch = P.kStretch * s.verts[i].lRest;
	float kb = P.kBend * 4;
	for (int i = 0; i < n; i++) s.qRests[i] = (kb / s.verts[i].lRest) * normalize(s.qRests[i]);

	s.dx.assign(n, vec3(0)); s.vels.assign(n, vec3(0)); s.lastVels.assign(n, vec3(0)); s.lastPos.resize(n);
	s.padding.assign(n, 0); s.maxStep.assign(n, INFINITY); s.numCols.assign(n, 0); s.cols.assign((size_t)n * MAXC, 0);
	s.fA.resize(n); s.fB.resize(n); s.HA.resize(n); s.HB.resize(n);
	s.detectionRadius = P.radius + 0.5f * P.barrierThickness;
	s.scaledDetectionRadius = s.detectionRadius * P.detectionScaler;
	if (2 * s.minSegLen < 2 * P.radius + P.barrierThickness) { fprintf(stderr, "segments too short for radius\n"); exit(1); }
	s.h = s.lastH = P.maxH;
}

// ---------- step pieces ----------
static void initItr(Sim& s) {
	auto& P = s.P; const float h = s.h;
#pragma omp parallel for schedule(static)
	for (int i = 0; i < s.N; i++) {
		vec3 vel = s.vels[i];
		vec3 d = h * vel;
		vec3 lastVel = s.lastVels[i]; s.lastVels[i] = vel;
		float pad = s.scaledDetectionRadius * s.rs[i];
		vec3 y = d + (h * h) * P.gravity;
		pad += length(y);
		if (s.verts[i].invMass != 0) {
			s.vels[i] = y;
			float g2 = length2(P.gravity);
			if (g2 > 0) {
				vec3 a = (vel - lastVel) / s.lastH;
				float sc = clamp(dot(a, P.gravity) / g2, 0.f, 1.f);
				d += (h * h * sc) * P.gravity;
			}
		}
		s.padding[i] = pad; s.dx[i] = d; s.lastPos[i] = s.verts[i].pos;
	}
}

static void endItr(Sim& s) {
	const float h = s.h, invH = 1 / h;
#pragma omp parallel for schedule(static)
	for (int i = 0; i < s.N; i++) {
		vec3 d = s.dx[i];
		if (s.verts[i].invMass != 0) s.vels[i] = d * invH * (1 - s.P.drag * h);
		s.verts[i].pos += d;
	}
}

// Broadphase: uniform grid, one cell per segment (by AABB centre), 27-cell query.
struct Grid { std::vector<uint32_t> key, idx, start; uint32_t size; float cell; };
static inline uint32_t hashCell(ivec3 c, uint32_t m) {
	return ((uint32_t)c.x * 73856093u ^ (uint32_t)c.y * 19349663u ^ (uint32_t)c.z * 83492791u) & (m - 1);
}

static void detectCollisions(Sim& s) {
	const int n = s.N;
	static std::vector<vec3> bmin, bmax; static std::vector<uint8_t> isSeg;
	bmin.resize(n); bmax.resize(n); isSeg.resize(n);
	float maxExt = 0;
#pragma omp parallel for schedule(static) reduction(max:maxExt)
	for (int i = 0; i < n; i++) {
		isSeg[i] = (s.verts[i].flags & hasNext) ? 1 : 0;
		if (!isSeg[i]) continue;
		vec3 p0 = s.lastPos[i], p1 = s.lastPos[s.nx[i]];
		float pad = max(s.padding[i], s.padding[s.nx[i]]);
		bmin[i] = min(p0, p1) - pad; bmax[i] = max(p0, p1) + pad;
		vec3 e = bmax[i] - bmin[i];
		maxExt = max(maxExt, max(e.x, max(e.y, e.z)));
	}
	static Grid g;
	g.cell = maxExt;
	uint32_t m = 1; while (m < (uint32_t)n * 2) m <<= 1;
	g.size = m;
	g.key.resize(n); g.idx.resize(n);
	std::vector<uint32_t> cnt(m + 1, 0);
	const float invC = 1 / g.cell;
	for (int i = 0; i < n; i++) {
		if (!isSeg[i]) { g.key[i] = UINT32_MAX; continue; }
		ivec3 c = ivec3(floor(0.5f * (bmin[i] + bmax[i]) * invC));
		g.key[i] = hashCell(c, m); cnt[g.key[i] + 1]++;
	}
	for (uint32_t k = 0; k < m; k++) cnt[k + 1] += cnt[k];
	g.start = cnt;
	{
		std::vector<uint32_t> fill(cnt.begin(), cnt.end() - 1);
		for (int i = 0; i < n; i++) if (g.key[i] != UINT32_MAX) g.idx[fill[g.key[i]]++] = i;
	}
	long long tot = 0; bool overflow = false;
#pragma omp parallel for schedule(dynamic, 256) reduction(+:tot) reduction(||:overflow)
	for (int a = 0; a < n; a++) {
		int nc = 0;
		if (isSeg[a]) {
			ivec3 c = ivec3(floor(0.5f * (bmin[a] + bmax[a]) * invC));
			const int a1i = s.nx[a];
			const int c0 = s.verts[a].cid, c1 = s.verts[a1i].cid;
			const int n1 = s.nx[a1i], p1i = s.pv[a], p2i = p1i >= 0 ? s.pv[p1i] : -1;
			const float ra = max(s.padding[a], s.padding[a1i]);
			for (int dz = -1; dz <= 1; dz++) for (int dy = -1; dy <= 1; dy++) for (int dxx = -1; dxx <= 1; dxx++) {
				uint32_t k = hashCell(c + ivec3(dxx, dy, dz), m);
				for (uint32_t t = g.start[k]; t < g.start[k + 1]; t++) {
					int b = g.idx[t];
					if (b == a || b == a1i || b == n1 || b == p1i || b == p2i) continue;
					const int bn = s.nx[b];
					if (any(lessThan(bmax[a], bmin[b])) || any(lessThan(bmax[b], bmin[a]))) continue;
					if (c0 == b || c1 == b || c0 == bn || c1 == bn) continue;
					const int b0 = s.verts[b].cid, b1 = s.verts[bn].cid;
					if (b0 == a || b1 == a || b0 == a1i || b1 == a1i) continue;
					vec3 a0 = s.lastPos[a];
					vec3 a1 = s.lastPos[a1i] - a0, q0 = s.lastPos[b] - a0, q1 = s.lastPos[bn] - a0;
					vec2 uv = Kit::segmentClosestPoints(vec3(0), a1, q0, q1);
					vec3 nrm = uv.x * a1 - mix(q0, q1, uv.y);
					float r = ra + max(s.padding[b], s.padding[bn]);
					if (length2(nrm) < r * r) {
						if (nc >= MAXC) { overflow = true; continue; }
						s.cols[a + (size_t)n * nc] = b; nc++;
					}
				}
			}
		}
		s.numCols[a] = nc; tot += nc;
	}
	if (overflow) s.colOverflow = true;
	s.totalCols += tot; s.detects++;
}


// Broadphase v2: multi-cell grid. Each segment is inserted into every cell its padded AABB overlaps (cell ~ typical extent);
// a pair (a,b) is tested only in the min corner cell of the overlap of their cell ranges, so each pair is seen once per a.
static void detectCollisions2(Sim& s) {
	double tB0 = now();
	const int n = s.N;
	static std::vector<vec3> bmin, bmax; static std::vector<ivec3> clo, chi; static std::vector<uint8_t> isSeg;
	static std::vector<float> ext; static std::vector<uint32_t> cnt, start, ent, nent, off;
	bmin.resize(n); bmax.resize(n); clo.resize(n); chi.resize(n); isSeg.resize(n); ext.resize(n); nent.resize(n + 1); off.resize(n + 1);
	int ns = 0;
#pragma omp parallel for schedule(static) reduction(+:ns)
	for (int i = 0; i < n; i++) {
		isSeg[i] = (s.verts[i].flags & hasNext) ? 1 : 0;
		if (!isSeg[i]) { ext[i] = 0; continue; }
		vec3 p0 = s.lastPos[i], p1 = s.lastPos[s.nx[i]];
		float pad = max(s.padding[i], s.padding[s.nx[i]]);
		bmin[i] = min(p0, p1) - pad; bmax[i] = max(p0, p1) + pad;
		vec3 e = bmax[i] - bmin[i]; ext[i] = max(e.x, max(e.y, e.z)); ns++;
	}
	// cell size: a fixed fraction of the mean extent (recomputed only now and then would also do)
	double se = 0;
#pragma omp parallel for reduction(+:se)
	for (int i = 0; i < n; i++) se += ext[i];
	static float cellScale = getenv("YB_CELL") ? atof(getenv("YB_CELL")) : 1.0f;
	const float cell = cellScale * (float)(se / max(ns, 1)), invC = 1 / cell;
	uint32_t m = 1; while (m < (uint32_t)n * 4) m <<= 1;
#pragma omp parallel for schedule(static)
	for (int i = 0; i < n; i++) {
		if (!isSeg[i]) { nent[i] = 0; continue; }
		clo[i] = ivec3(floor(bmin[i] * invC)); chi[i] = ivec3(floor(bmax[i] * invC));
		ivec3 d = chi[i] - clo[i] + 1; nent[i] = d.x * d.y * d.z;
	}
	off[0] = 0; for (int i = 0; i < n; i++) off[i + 1] = off[i] + nent[i];
	const uint32_t E = off[n];
	static std::vector<uint32_t> ekey, eseg; ekey.resize(E); eseg.resize(E);
#pragma omp parallel for schedule(static)
	for (int i = 0; i < n; i++) {
		if (!isSeg[i]) continue;
		uint32_t o = off[i];
		for (int z = clo[i].z; z <= chi[i].z; z++) for (int y = clo[i].y; y <= chi[i].y; y++) for (int x = clo[i].x; x <= chi[i].x; x++)
			ekey[o++] = hashCell(ivec3(x, y, z), m);
	}
	cnt.assign(m + 1, 0);
	for (uint32_t e = 0; e < E; e++) cnt[ekey[e] + 1]++;
	for (uint32_t k = 0; k < m; k++) cnt[k + 1] += cnt[k];
	start = cnt;
	ent.resize(E);
	for (int i = 0; i < n; i++) for (uint32_t e = off[i]; e < off[i + 1]; e++) ent[cnt[ekey[e]]++] = i;
	static double tb = 0, tq = 0; static long long cv = 0, cm = 0, ca = 0; double tq0 = now(); tb += tq0 - tB0;
	long long tot = 0, lcv = 0, lcm = 0, lca = 0; bool overflow = false;
#pragma omp parallel for schedule(dynamic, 256) reduction(+:tot,lcv,lcm,lca) reduction(||:overflow)
	for (int a = 0; a < n; a++) {
		int nc = 0;
		if (isSeg[a]) {
			const int a1i = s.nx[a];
			const int c0 = s.verts[a].cid, c1 = s.verts[a1i].cid;
			const int n1 = s.nx[a1i], p1i = s.pv[a], p2i = p1i >= 0 ? s.pv[p1i] : -1;
			const float ra = max(s.padding[a], s.padding[a1i]);
			const vec3 a0 = s.lastPos[a], a1 = s.lastPos[a1i] - a0;
			uint32_t eo = off[a];
			for (int z = clo[a].z; z <= chi[a].z; z++) for (int y = clo[a].y; y <= chi[a].y; y++) for (int x = clo[a].x; x <= chi[a].x; x++) {
				uint32_t k = ekey[eo++];
				for (uint32_t t = start[k]; t < start[k + 1]; t++) {
					int b = ent[t]; lcv++;
					if (b == a || b == a1i || b == n1 || b == p1i || b == p2i) continue;
					// test the pair only in the min corner cell of the overlap of the two cell ranges
					if (max(clo[a].x, clo[b].x) != x || max(clo[a].y, clo[b].y) != y || max(clo[a].z, clo[b].z) != z) continue;
					lcm++;
					if (any(lessThan(bmax[a], bmin[b])) || any(lessThan(bmax[b], bmin[a]))) continue;
					lca++;
					const int bn = s.nx[b];
					if (c0 == b || c1 == b || c0 == bn || c1 == bn) continue;
					const int b0 = s.verts[b].cid, b1 = s.verts[bn].cid;
					if (b0 == a || b1 == a || b0 == a1i || b1 == a1i) continue;
					vec3 q0 = s.lastPos[b] - a0, q1 = s.lastPos[bn] - a0;
					vec2 uv = Kit::segmentClosestPoints(vec3(0), a1, q0, q1);
					vec3 nrm = uv.x * a1 - mix(q0, q1, uv.y);
					float r = ra + max(s.padding[b], s.padding[bn]);
					if (length2(nrm) < r * r) {
						if (nc >= MAXC) { overflow = true; continue; }
						s.cols[a + (size_t)n * nc] = b; nc++;
					}
				}
			}
		}
		s.numCols[a] = nc; tot += nc;
	}
	if (overflow) s.colOverflow = true;
	s.totalCols += tot; s.detects++;
	tq += now() - tq0; cv += lcv; cm += lcm; ca += lca;
	if (getenv("YB_PROF") && s.detects % 1120 == 0) printf("  bp build %.1f ms query %.1f ms per frame-equiv; per seg: visited %.1f mincorner %.1f aabb %.1f contacts %.1f\n", tb*1e3/10, tq*1e3/10, (double)cv/s.detects/n, (double)cm/s.detects/n, (double)ca/s.detects/n, (double)s.totalCols/s.detects/n), tb = tq = 0, cv = cm = ca = 0;
}

static void buildCandidates(Sim& s, float infl) {
	double tB0 = now();
	const int n = s.N;
	static std::vector<vec3> bmin, bmax; static std::vector<ivec3> clo, chi; static std::vector<uint8_t> isSeg;
	static std::vector<float> ext; static std::vector<uint32_t> cnt, start, ent, nent, off;
	bmin.resize(n); bmax.resize(n); clo.resize(n); chi.resize(n); isSeg.resize(n); ext.resize(n); nent.resize(n + 1); off.resize(n + 1);
	int ns = 0;
#pragma omp parallel for schedule(static) reduction(+:ns)
	for (int i = 0; i < n; i++) {
		isSeg[i] = (s.verts[i].flags & hasNext) ? 1 : 0;
		if (!isSeg[i]) { ext[i] = 0; continue; }
		vec3 p0 = s.lastPos[i], p1 = s.lastPos[s.nx[i]];
		float pad = max(s.padding[i], s.padding[s.nx[i]]);
		bmin[i] = min(p0, p1) - pad - infl; bmax[i] = max(p0, p1) + pad + infl;
		vec3 e = bmax[i] - bmin[i]; ext[i] = max(e.x, max(e.y, e.z)); ns++;
	}
	// cell size: a fixed fraction of the mean extent (recomputed only now and then would also do)
	double se = 0;
#pragma omp parallel for reduction(+:se)
	for (int i = 0; i < n; i++) se += ext[i];
	static float cellScale = getenv("YB_CELL") ? atof(getenv("YB_CELL")) : 1.0f;
	const float cell = cellScale * (float)(se / max(ns, 1)), invC = 1 / cell;
	uint32_t m = 1; while (m < (uint32_t)n * 4) m <<= 1;
#pragma omp parallel for schedule(static)
	for (int i = 0; i < n; i++) {
		if (!isSeg[i]) { nent[i] = 0; continue; }
		clo[i] = ivec3(floor(bmin[i] * invC)); chi[i] = ivec3(floor(bmax[i] * invC));
		ivec3 d = chi[i] - clo[i] + 1; nent[i] = d.x * d.y * d.z;
	}
	off[0] = 0; for (int i = 0; i < n; i++) off[i + 1] = off[i] + nent[i];
	const uint32_t E = off[n];
	static std::vector<uint32_t> ekey, eseg; ekey.resize(E); eseg.resize(E);
#pragma omp parallel for schedule(static)
	for (int i = 0; i < n; i++) {
		if (!isSeg[i]) continue;
		uint32_t o = off[i];
		for (int z = clo[i].z; z <= chi[i].z; z++) for (int y = clo[i].y; y <= chi[i].y; y++) for (int x = clo[i].x; x <= chi[i].x; x++)
			ekey[o++] = hashCell(ivec3(x, y, z), m);
	}
	cnt.assign(m + 1, 0);
	for (uint32_t e = 0; e < E; e++) cnt[ekey[e] + 1]++;
	for (uint32_t k = 0; k < m; k++) cnt[k + 1] += cnt[k];
	start = cnt;
	ent.resize(E);
	for (int i = 0; i < n; i++) for (uint32_t e = off[i]; e < off[i + 1]; e++) ent[cnt[ekey[e]]++] = i;
	static double tb = 0, tq = 0; static long long cv = 0, cm = 0, ca = 0; (void)cv; (void)cm; (void)ca; (void)tq; (void)tb; double tq0 = now(); tb += tq0 - tB0;
	long long tot = 0, lcv = 0, lcm = 0, lca = 0; bool overflow = false;
#pragma omp parallel for schedule(dynamic, 256) reduction(+:tot,lcv,lcm,lca) reduction(||:overflow)
	for (int a = 0; a < n; a++) {
		int nc = 0;
		if (isSeg[a]) {
			const int a1i = s.nx[a];
			const int c0 = s.verts[a].cid, c1 = s.verts[a1i].cid;
			const int n1 = s.nx[a1i], p1i = s.pv[a], p2i = p1i >= 0 ? s.pv[p1i] : -1;
			const float ra = max(s.padding[a], s.padding[a1i]);

			uint32_t eo = off[a];
			for (int z = clo[a].z; z <= chi[a].z; z++) for (int y = clo[a].y; y <= chi[a].y; y++) for (int x = clo[a].x; x <= chi[a].x; x++) {
				uint32_t k = ekey[eo++];
				for (uint32_t t = start[k]; t < start[k + 1]; t++) {
					int b = ent[t]; lcv++;
					if (b == a || b == a1i || b == n1 || b == p1i || b == p2i) continue;
					// test the pair only in the min corner cell of the overlap of the two cell ranges
					if (max(clo[a].x, clo[b].x) != x || max(clo[a].y, clo[b].y) != y || max(clo[a].z, clo[b].z) != z) continue;
					lcm++;
					if (any(lessThan(bmax[a], bmin[b])) || any(lessThan(bmax[b], bmin[a]))) continue;
					lca++;
					const int bn = s.nx[b];
					if (c0 == b || c1 == b || c0 == bn || c1 == bn) continue;
					const int b0 = s.verts[b].cid, b1 = s.verts[bn].cid;
					if (b0 == a || b1 == a || b0 == a1i || b1 == a1i) continue;
					if (nc >= MAXCAND) { overflow = true; continue; }
					s.cand[a + (size_t)n * nc] = b; nc++;
				}
			}
		}
		s.ncand[a] = nc; tot += nc;
	}
	s.candOverflow = overflow; s.candTotal = tot;
	tq += now() - tq0;
}


// Broadphase v3: Verlet-style candidate list. Candidates = pairs whose AABBs, inflated by `skin`, overlap at build time.
// While every vertex has moved < skin/2 and every padding grew < skin/2 since the build, any pair whose current AABBs
// overlap is in the list, so filtering the list each step gives exactly the contacts of a full search.
static void detectCollisions3(Sim& s) {
	const int n = s.N;
	static float skinF = getenv("YB_SKIN") ? atof(getenv("YB_SKIN")) : 0.5f;
	const float skin = skinF * s.detectionRadius;
	if (s.cand.empty()) { s.cand.assign((size_t)n * MAXCAND, 0); s.ncand.assign(n, 0); s.posB.resize(n); s.padB.resize(n); }
	float md = 0;
	if (s.candValid) {
#pragma omp parallel for schedule(static) reduction(max:md)
		for (int i = 0; i < n; i++) md = max(md, max(length(s.lastPos[i] - s.posB[i]), s.padding[i] - s.padB[i]));
	}
	if (!s.candValid || md > 0.5f * skin) {
		buildCandidates(s, skin);
		s.candValid = !s.candOverflow; s.rebuilds++;
		if (s.candOverflow) { s.candValid = false; detectCollisions2(s); return; }
		s.posB = s.lastPos; s.padB = s.padding;
	}
	long long tot = 0; bool overflow = false;
#pragma omp parallel for schedule(dynamic, 256) reduction(+:tot) reduction(||:overflow)
	for (int a = 0; a < n; a++) {
		int nc = 0;
		const int nca = s.ncand[a];
		if (nca) {
			const int a1i = s.nx[a];
			const float ra = max(s.padding[a], s.padding[a1i]);
			const vec3 a0 = s.lastPos[a], a1 = s.lastPos[a1i] - a0;
			const vec3 amin = min(a0, s.lastPos[a1i]) - ra, amax = max(a0, s.lastPos[a1i]) + ra;
			for (int k = 0; k < nca; k++) {
				int b = s.cand[a + (size_t)n * k]; const int bn = s.nx[b];
				const float rb = max(s.padding[b], s.padding[bn]);
				vec3 b0w = s.lastPos[b], b1w = s.lastPos[bn];
				if (any(lessThan(amax, min(b0w, b1w) - rb)) || any(lessThan(max(b0w, b1w) + rb, amin))) continue;
				vec3 q0 = b0w - a0, q1 = b1w - a0;
				vec2 uv = Kit::segmentClosestPoints(vec3(0), a1, q0, q1);
				vec3 nrm = uv.x * a1 - mix(q0, q1, uv.y);
				float r = ra + rb;
				if (length2(nrm) < r * r) {
					if (nc >= MAXC) { overflow = true; continue; }
					s.cols[a + (size_t)n * nc] = b; nc++;
				}
			}
		}
		s.numCols[a] = nc; tot += nc;
	}
	if (overflow) s.colOverflow = true;
	s.totalCols += tot; s.detects++; s.candSum += s.candTotal;
}
static void recomputeStepLimit(Sim& s) {
	const int n = s.N;
#pragma omp parallel for schedule(static)
	for (int i = 0; i < n; i++) {
		float minDist = INFINITY;
		if (s.verts[i].flags & hasNext) {
			vec3 a0 = s.lastPos[i], a1 = s.lastPos[s.nx[i]] - a0;
			minDist = s.padding[i] - s.detectionRadius * s.rs[i];
			for (int k = 0; k < s.numCols[i]; k++) {
				int o = s.cols[i + (size_t)n * k];
				vec3 b0 = s.lastPos[o] - a0, b1 = s.lastPos[s.nx[o]] - a0;
				vec2 uv = Kit::segmentClosestPoints(vec3(0), a1, b0, b1);
				vec3 nrm = uv.x * a1 - mix(b0, b1, uv.y);
				minDist = min(minDist, (0.9f * 0.5f) * length(nrm));
			}
		}
		s.maxStep[i] = minDist;
	}
}

static void cosseratItr(Sim& s) {
	auto& P = s.P; const int n = s.N; const float h = s.h;
	const float damping = P.damping / h;
	const float fricK = P.kFriction;
	const float fricMu = P.frictionCoeff;
	// Pass A: per-segment energies (reads dx), writes fA/HA (to vertex i) and fB/HB (to vertex i+1)
#pragma omp parallel for schedule(dynamic, 512)
	for (int tid = 0; tid < n; tid++) {
		Vertex v0 = s.verts[tid];
		vec3 d = s.dx[tid];
		hess3 H(1 / (v0.invMass * h * h));
		vec3 f = 1 / (h * h * v0.invMass) * (s.vels[tid] - d);
		if (v0.invMass == 0) { H = hess3(0); f = vec3(0); }
		if (v0.cid >= 0) {
			constexpr float stiffness = 4e1f;
			vec3 p0 = s.lastPos[v0.cid], p0dx = s.dx[v0.cid];
			f -= stiffness * ((v0.pos - p0) + (d - p0dx) + damping * d);
			H.diag += stiffness * (1 + damping);
		}
		if (gTargetK > 0 && v0.invMass != 0) {
			float k = gTargetK / v0.invMass;
			f -= k * ((v0.pos + d) - gTarget[tid]);
			H.diag += k;
		}
		// sphere collider penalty (not in upstream; stand-in for the SDF body)
		if (P.sphereR > 0 && v0.invMass != 0) {
			vec3 x = v0.pos + d - P.sphereC;
			float L = length(x);
			float gap = L - P.sphereR - P.radius - 0.5f * P.barrierThickness;
			if (gap < 0) {
				vec3 nn = x / L;
				float k = 4 / (v0.invMass * h * h);
				f += -k * gap * nn;
				H += hess3::outer(nn) * k;
				// simple friction: damp tangential motion
				vec3 ut = d - dot(d, nn) * nn;
				float fk = min(fricK, fricMu * k * -gap / max(length(ut), 1e-12f));
				f -= fk * ut; hess3 op = hess3::outer(nn); op.diag -= 1; H -= op * fk;
			}
		}
		vec3 f2(0); hess3 H2(0);
		if (v0.flags & hasNext) {
			const int t1 = s.nx[tid];
			vec3 p1 = s.lastPos[t1], p1dx = s.dx[t1];
			{
				float invl = 1 / v0.lRest;
				vec3 c = ((p1 - v0.pos) + (p1dx - d)) * invl - s.qs[tid] * vec3(1, 0, 0);
				float k = v0.kStretch * invl, dd = k * invl;
				f += k * c - (damping * dd) * d;
				f2 += -k * c - (damping * dd) * p1dx;
				dd *= 1 + damping; H.diag += dd; H2.diag += dd;
			}
			const int nc = s.numCols[tid];
			for (int i = 0; i < nc; i++) {
				int colID = s.cols[tid + (size_t)n * i];
				const int c1i = s.nx[colID];
				const float sc = 0.5f * (s.rs[tid] + s.rs[colID]);
				const float invb = 1 / (P.barrierThickness * sc), radius2 = 2 * P.radius * sc, kCol = P.kCollision * invb;
				vec3 b0 = s.lastPos[colID], b1 = s.lastPos[c1i], db0 = s.dx[colID], db1 = s.dx[c1i];
				vec2 uv = Kit::segmentClosestPoints(vec3(0), (p1 - v0.pos) + (p1dx - d), (b0 - v0.pos) + (db0 - d), (b1 - v0.pos) + (db1 - d));
				vec3 dpos = mix(v0.pos, p1, uv.x) - mix(b0, b1, uv.y);
				vec3 ddpos = mix(d, p1dx, uv.x) - mix(db0, db1, uv.y);
				vec3 normal = dpos + ddpos;
				float dist = length(normal); normal *= 1 / dist;
				uv.y = uv.x; uv.x = 1 - uv.x;
				dist = (dist - radius2) * invb;
				if (dist > 1) continue;
				dist = max(dist, 1e-3f);
				float invd = 1 / dist, logd = log(dist);
				float dH = (-3 + (2 + invd) * invd - 2 * logd) * kCol * invb;
				float ff = -(1 - dist) * (dist - 1 + 2 * dist * logd) * invd * kCol;
				f += (ff * uv.x - damping * dH * uv.x * uv.x * dot(normal, d)) * normal;
				f2 += (ff * uv.y - damping * dH * uv.y * uv.y * dot(normal, p1dx)) * normal;
				dH *= 1 + damping;
				hess3 op = hess3::outer(normal);
				H += op * (dH * uv.x * uv.x); H2 += op * (dH * uv.y * uv.y);
				vec3 u = ddpos - dot(normal, ddpos) * normal;
				float ul = length(u);
				if (ul > 0) {
					float f1 = glm::min(fricK, fricMu * ff / ul);
					op.diag -= 1;
					f -= f1 * uv.x * u; H -= op * (uv.x * uv.x * f1);
					f2 -= f1 * uv.y * u; H2 -= op * (uv.y * uv.y * f1);
				}
			}
		}
		s.fA[tid] = f; s.HA[tid] = H; s.fB[tid] = f2; s.HB[tid] = H2;
	}
	// Pass B: per-vertex local 3x3 solve (Jacobi)
#pragma omp parallel for schedule(static)
	for (int tid = 0; tid < n; tid++) {
		const Vertex& v0 = s.verts[tid];
		if (v0.invMass == 0) continue;
		vec3 f = s.fA[tid]; hess3 H = s.HA[tid];
		float lim = P.useStepSizeLimit ? s.maxStep[tid] : INFINITY;
		if (v0.flags & hasPrev) {
			const int pp = s.pv[tid];
			f += s.fB[pp]; H += s.HB[pp];
			if (P.useStepSizeLimit) lim = min(lim, s.maxStep[pp]);
		}
		vec3 d = s.dx[tid] + P.accelerationRatio * (inverse((mat3)H) * f);
		if (P.useStepSizeLimit) { float l = length(d); if (l > lim && l > 0) d *= lim / l; }
		s.dx[tid] = d;
	}
	// Orientation update (double-buffered)
#pragma omp parallel for schedule(static)
	for (int tid = 0; tid < n; tid++) {
		Vertex v0 = s.verts[tid];
		Rotor q0 = s.qs[tid];
		if (!(v0.flags & fixOrientation) && (v0.flags & hasNext)) {
			const int t1 = s.nx[tid];
			vec3 d = s.dx[tid], p1 = s.verts[t1].pos, p1dx = s.dx[t1];
			vec3 t = ((p1 - v0.pos) + (p1dx - d)) / v0.lRest;
			t *= -2 * v0.kStretch;
			vec4 b(0);
			if (v0.flags & hasPrev) {
				Rotor qRest(s.qRests[s.pv[tid]]); Rotor qq = s.qs[s.pv[tid]];
				float sg = dot((qq.inverse() * q0).v, qRest.v) > 0 ? 1.f : -1.f;
				b += sg * (qq * qRest).v;
			}
			if (v0.flags & hasNextOrientation) {
				Rotor qRest(s.qRests[tid]); Rotor qq = s.qs[t1];
				float sg = dot((q0.inverse() * qq).v, qRest.v) > 0 ? 1.f : -1.f;
				b += sg * (qq * qRest.inverse()).v;
			}
			float lambda = length(t) + length(b);
			q0 = Rotor(normalize((Rotor(t) * Rotor(b) * Rotor(1)).v + lambda * b));
		}
		s.qsTmp[tid] = q0;
	}
	std::swap(s.qs, s.qsTmp);
}


static void advance(Sim& s, float frameDt) {
	int steps = max(1, (int)ceil(frameDt / s.P.maxH));
	s.lastH = s.h; s.h = frameDt / steps;
	for (int k = 0; k < steps; k++, s.stepCounter++) {
		double t0 = now();
		initItr(s);
		double t1 = now();
		if (s.P.detectionPeriod > 0 && s.stepCounter % s.P.detectionPeriod == 0) { static bool v1 = getenv("YB_BP1") != nullptr; static int bp = getenv("YB_BP") ? atoi(getenv("YB_BP")) : 3; if (v1 || bp == 1) detectCollisions(s); else if (bp == 2) detectCollisions2(s); else detectCollisions3(s); }
		double t2 = now();
		if (s.P.useStepSizeLimit) recomputeStepLimit(s);
		for (int i = 0; i < s.P.numItr; i++) cosseratItr(s);
		double t3 = now();
		endItr(s);
		double t4 = now();
		s.tDetect += t2 - t1; s.tIter += t3 - t2; s.tOther += (t1 - t0) + (t4 - t3);
	}
	s.time += frameDt;
}

static void writeFrame(Sim& s, const char* path) {
	FILE* f = fopen(path, "wb");
	for (int i = 0; i < s.N; i++) fwrite(&s.verts[i].pos, sizeof(vec3), 1, f);
	fclose(f);
}

static void writeBCC(Sim& s, const std::vector<int>& curveStart, const char* path) {
	FILE* f = fopen(path, "wb");
	BCCHeader hd{}; memcpy(hd.sign, "BCC", 3); hd.byteCount = 0x44; hd.curveType[0] = 'P'; hd.curveType[1] = 'L'; hd.dimensions = 3; hd.upDimension = 1;
	hd.curveCount = curveStart.size() - 1; hd.totalControlPointCount = s.N; fwrite(&hd, sizeof hd, 1, f);
	for (size_t c = 0; c + 1 < curveStart.size(); c++) {
		int np = curveStart[c + 1] - curveStart[c]; int w = gClosed[c] ? -np : np; fwrite(&w, 4, 1, f);
		for (int i = curveStart[c]; i < curveStart[c + 1]; i++) fwrite(&s.verts[i].pos, sizeof(vec3), 1, f);
	}
	fclose(f);
}

int main(int argc, char** argv) {
	if (argc < 3) {
		fprintf(stderr, "usage: yb_cpu file.bcc frames [scale segLen curveRadius pinTopFrac outPrefix sphereR]\n");
		return 1;
	}
	setvbuf(stdout, nullptr, _IOLBF, 0);
	Sim s;
	int frames = atoi(argv[2]);
	float scale = argc > 3 ? atof(argv[3]) : 0.01f;
	float segLen = argc > 4 ? atof(argv[4]) : 3e-3f;
	float curveR = argc > 5 ? atof(argv[5]) : 1.5e-3f;
	float pinTop = argc > 6 ? atof(argv[6]) : 0.01f;  // metres from top pinned
	const char* out = argc > 7 ? argv[7] : nullptr;
	float sphereR = argc > 8 ? atof(argv[8]) : 0;
	const float ratio = 0.05f;
	s.P.radius = ratio * curveR; s.P.barrierThickness = 2 * (1 - ratio) * curveR;
	if (getenv("YB_ITR")) s.P.numItr = atoi(getenv("YB_ITR"));
	if (getenv("YB_H")) s.P.maxH = atof(getenv("YB_H"));
	if (getenv("YB_DET")) s.P.detectionPeriod = atoi(getenv("YB_DET"));
	if (getenv("YB_DRAG")) s.P.drag = atof(getenv("YB_DRAG"));
	if (getenv("YB_KS")) s.P.kStretch = atof(getenv("YB_KS"));
	if (getenv("YB_KB")) s.P.kBend = atof(getenv("YB_KB"));
	if (getenv("YB_KC")) s.P.kCollision = atof(getenv("YB_KC"));
	if (getenv("YB_DAMP")) s.P.damping = atof(getenv("YB_DAMP"));
	if (getenv("YB_DS")) s.P.detectionScaler = atof(getenv("YB_DS"));
	if (getenv("YB_DENS")) s.P.density = atof(getenv("YB_DENS"));
	if (getenv("YB_MU")) s.P.frictionCoeff = atof(getenv("YB_MU"));
	if (getenv("YB_KF")) s.P.kFriction = atof(getenv("YB_KF"));

	std::vector<int> curveStart;
	double tl = now();
	loadBCC(s, argv[1], scale, segLen, curveStart);
	// bounds
	vec3 lo(FLT_MAX), hi(-FLT_MAX);
	for (auto& v : s.verts) { lo = min(lo, v.pos); hi = max(hi, v.pos); }
	if (getenv("YB_RADSCALE")) {
		FILE* f = fopen(getenv("YB_RADSCALE"), "rb"); if (!f) { perror("radscale"); return 1; }
		size_t k = fread(s.rs.data(), 4, s.N, f); fclose(f);
		if ((int)k != s.N) { fprintf(stderr, "radscale count %zu != verts %d\n", k, s.N); return 1; }
	}
	configure(s);
	if (getenv("YB_RESTLEN")) {   // float32 per vertex: rest length scale of the segment starting there (after configure: mass and frames keep the generated length)
		std::vector<float> rl(s.N);
		FILE* f = fopen(getenv("YB_RESTLEN"), "rb"); if (!f) { perror("restlen"); return 1; }
		size_t k = fread(rl.data(), 4, s.N, f); fclose(f);
		if ((int)k != s.N) { fprintf(stderr, "restlen count %zu != verts %d\n", k, s.N); return 1; }
		double sum = 0; for (int i = 0; i < s.N; i++) { s.verts[i].lRest *= rl[i]; sum += rl[i]; }
		printf("restlen scale mean %.4f\n", sum / s.N);
		// Round E8 ramp: YB_RESTLEN_RAMP=F moves each rest length linearly from YB_RESTLEN_FROM's scale (default 1) to YB_RESTLEN's over the
		// first F frames of one run, so the yarn tightens gradually without restarts (restarts reset the rest bends). Off unless set.
		if (getenv("YB_RESTLEN_RAMP")) {
			gRampFrames = atoi(getenv("YB_RESTLEN_RAMP")); gL0.resize(s.N); gL1.resize(s.N);
			std::vector<float> r0(s.N, 1.f);
			if (getenv("YB_RESTLEN_FROM")) {
				FILE* g = fopen(getenv("YB_RESTLEN_FROM"), "rb"); if (!g) { perror("restlen_from"); return 1; }
				size_t k0 = fread(r0.data(), 4, s.N, g); fclose(g);
				if ((int)k0 != s.N) { fprintf(stderr, "restlen_from count %zu != verts %d\n", k0, s.N); return 1; }
			}
			for (int i = 0; i < s.N; i++) { float lg = s.verts[i].lRest / rl[i]; gL0[i] = lg * r0[i]; gL1[i] = s.verts[i].lRest; s.verts[i].lRest = gL0[i]; }
			printf("restlen ramp over %d frames\n", gRampFrames);
		}
	}
	if (getenv("YB_BEND_RAMP")) {   // Round E8: YB_BEND_RAMP=F turns every rest bend (rest Darboux rotor) toward straight and untwisted (identity), linearly over F frames
		// starting at frame YB_BEND_START (default 0), to the share YB_BEND_TO (default 1 = fully straight, Stitch Meshes' rest rod); YB_BEND_MASK: float32 per vertex, weight 0..1 (default 1).
		// Bend stiffness is unchanged (the rotor's length). Off unless set.
		gBendFrames = atoi(getenv("YB_BEND_RAMP")); gBendStart = getenv("YB_BEND_START") ? atoi(getenv("YB_BEND_START")) : 0; gBendTo = getenv("YB_BEND_TO") ? atof(getenv("YB_BEND_TO")) : 1.f;
		gQ0 = s.qRests; gBendMask.assign(s.N, 1.f);
		if (getenv("YB_BEND_MASK")) {
			FILE* g = fopen(getenv("YB_BEND_MASK"), "rb"); if (!g) { perror("bend_mask"); return 1; }
			size_t k0 = fread(gBendMask.data(), 4, s.N, g); fclose(g);
			if ((int)k0 != s.N) { fprintf(stderr, "bend_mask count %zu != verts %d\n", k0, s.N); return 1; }
		}
		printf("rest-bend ramp toward straight: %.2f over %d frames from frame %d\n", gBendTo, gBendFrames, gBendStart);
	}
	if (getenv("YB_TARGET")) {
		gTarget.resize(s.N);
		FILE* f = fopen(getenv("YB_TARGET"), "rb"); if (!f) { perror("target"); return 1; }
		size_t k = fread(gTarget.data(), sizeof(vec3), s.N, f); fclose(f);
		if ((int)k != s.N) { fprintf(stderr, "target count %zu != verts %d\n", k, s.N); return 1; }
	}
	if (getenv("YB_PINS")) {   // float32 [x y z r]*: pin every vertex within r of the point (YarnBall fixVertex)
		FILE* f = fopen(getenv("YB_PINS"), "rb"); float q[4];
		while (fread(q, 4, 4, f) == 4) for (auto& v : s.verts) if (length2(v.pos - vec3(q[0], q[1], q[2])) < q[3] * q[3]) v.invMass = 0;
		fclose(f); pinTop = -1;
	}
	// pin the top band
	int pinned = 0;
	for (auto& v : s.verts) { if (pinTop >= 0 && v.pos.y > hi.y - pinTop) v.invMass = 0; if (v.invMass == 0) pinned++; }
	if (sphereR > 0) {
		s.P.sphereR = sphereR;
		// sphere centred under the swatch, its top just below the swatch's lowest point
		s.P.sphereC = vec3(0.5f * (lo.x + hi.x), lo.y - sphereR * 0.6f, 0.5f * (lo.z + hi.z) + sphereR * 0.3f);
	}
	int threads = 1;
#ifdef _OPENMP
	threads = omp_get_max_threads();
#endif
	printf("verts %d curves %zu bbox %.3f x %.3f x %.3f m  seg [%.4f,%.4f]  pinned %d  threads %d  load %.2fs\n",
		s.N, curveStart.size() - 1, hi.x - lo.x, hi.y - lo.y, hi.z - lo.z, s.minSegLen, s.maxSegLen, pinned, threads, now() - tl);
	printf("h %.2e itr %d det %d -> %d substeps/frame\n", s.P.maxH, s.P.numItr, s.P.detectionPeriod, (int)ceil((1 / 30.f) / s.P.maxH));
	if (out) {
		std::string p = std::string(out) + "_curves.bin";
		FILE* f = fopen(p.c_str(), "wb"); int nc = curveStart.size(); fwrite(&nc, 4, 1, f); fwrite(curveStart.data(), 4, nc, f); fclose(f);
		writeFrame(s, (std::string(out) + "_f0000.bin").c_str());
	}
	double tStart = now();
	// Optional relax phase (Round E3): for the first YB_RELAX frames gravity is off and drag is YB_RELAX_DRAG (default 30 /s), so the yarn settles to its
	// rest lengths and contacts before the swatch is hung (Stitch Meshes relaxes its generated yarn without gravity, heavily damped).  Off unless set.
	const int relaxFrames = getenv("YB_RELAX") ? atoi(getenv("YB_RELAX")) : 0;
	const vec3 g0 = s.P.gravity; const float drag0 = s.P.drag, dragR = getenv("YB_RELAX_DRAG") ? atof(getenv("YB_RELAX_DRAG")) : 30.f;
	const float tgtK = getenv("YB_TARGET_K") ? atof(getenv("YB_TARGET_K")) : 300.f; const int tgtFrames = getenv("YB_TARGET_FRAMES") ? atoi(getenv("YB_TARGET_FRAMES")) : relaxFrames;
	if (!gTarget.empty()) printf("target: pull %.0f /s^2 for %d frames (ramped down over the second half)\n", tgtK, tgtFrames);
	if (relaxFrames > 0) printf("relax: %d frames without gravity, drag %.1f /s, then gravity and drag %.2f /s\n", relaxFrames, dragR, drag0);
	for (int fr = 1; fr <= frames; fr++) {
		double t0 = now();
		if (fr <= relaxFrames) { s.P.gravity = vec3(0); s.P.drag = dragR; } else { s.P.gravity = g0; s.P.drag = drag0; }
		if (gBendFrames > 0 && fr > gBendStart && fr <= gBendStart + gBendFrames) {
			float u = gBendTo * (fr - gBendStart) / (float)gBendFrames;
			for (int i = 0; i < s.N; i++) {
				vec4 q = gQ0[i]; float m = length(q); if (m == 0) continue; q /= m; if (q.w < 0) q = -q;
				float w = u * gBendMask[i]; s.qRests[i] = m * normalize((1 - w) * q + w * vec4(0, 0, 0, 1));
			}
		}
		if (gRampFrames > 0 && fr <= gRampFrames) { float u = fr / (float)gRampFrames; for (int i = 0; i < s.N; i++) s.verts[i].lRest = gL0[i] + u * (gL1[i] - gL0[i]); }
		if (!gTarget.empty()) { float u = fr <= tgtFrames / 2 ? 1.f : fr <= tgtFrames ? (tgtFrames - fr) / (0.5f * tgtFrames) : 0.f; gTargetK = tgtK * u; }
		advance(s, 1 / 30.f);
		double t1 = now();
		double ke = 0, vmax = 0;
		for (int i = 0; i < s.N; i++) { double v2 = length2(s.vels[i]); vmax = std::max(vmax, v2); }
		vec3 mn(FLT_MAX); for (auto& v : s.verts) mn = min(mn, v.pos);
		bool bad = false; for (auto& v : s.verts) if (!all(isfinite(v.pos))) { bad = true; break; }
		if (fr <= 3 || fr % 10 == 0 || bad)
			printf("frame %4d  %7.1f ms  vmax %.4f m/s  lowest y %.4f  cols/seg %.1f%s%s\n", fr, (t1 - t0) * 1e3, sqrt(vmax), mn.y,
				s.detects ? (double)s.totalCols / s.detects / s.N : 0.0, s.colOverflow ? "  OVERFLOW" : "", bad ? "  NAN" : "");
		if (bad) return 2;
		if (getenv("YB_OUTBCC") && (fr == frames || (getenv("YB_BCCEVERY") && fr % atoi(getenv("YB_BCCEVERY")) == 0))) {
			char buf[512]; snprintf(buf, sizeof buf, getenv("YB_OUTBCC"), fr); writeBCC(s, curveStart, buf);
		}
		if (out && (fr % 10 == 0 || fr == frames)) {
			char buf[512]; snprintf(buf, sizeof buf, "%s_f%04d.bin", out, fr); writeFrame(s, buf);
		}
	}
	double tot = now() - tStart;
	if (s.rebuilds) printf("candidate rebuilds %d of %d detects, candidates/seg %.1f\n", s.rebuilds, s.detects, (double)s.candSum / s.detects / s.N);
	printf("total %.1fs for %d frames = %.1f ms/frame (detect %.0f%%, iterate %.0f%%, other %.0f%%)\n", tot, frames, tot / frames * 1e3,
		100 * s.tDetect / tot, 100 * s.tIter / tot, 100 * s.tOther / tot);
	return 0;
}
