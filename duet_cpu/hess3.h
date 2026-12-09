#pragma once
// Minimal stand-in for Kitten::hess3 (symmetric 3x3), gcc-friendly (no anonymous struct of glm vecs).
namespace Kitten {
	struct hess3 {
		glm::vec3 diag; glm::vec3 upperTriangle; // xy, xz, yz
		hess3() {}
		hess3(float d) : diag(d), upperTriangle(0) {}
		float& operator[](int i) { return i < 3 ? diag[i] : upperTriangle[i - 3]; }
		hess3 operator+(const hess3& m) const { hess3 r; r.diag = diag + m.diag; r.upperTriangle = upperTriangle + m.upperTriangle; return r; }
		hess3 operator-(const hess3& m) const { hess3 r; r.diag = diag - m.diag; r.upperTriangle = upperTriangle - m.upperTriangle; return r; }
		hess3& operator+=(const hess3& m) { diag += m.diag; upperTriangle += m.upperTriangle; return *this; }
		hess3& operator-=(const hess3& m) { diag -= m.diag; upperTriangle -= m.upperTriangle; return *this; }
		hess3 operator*(float s) const { hess3 r; r.diag = diag * s; r.upperTriangle = upperTriangle * s; return r; }
		static hess3 outer(glm::vec3 v) { hess3 m; m.diag = v * v; m.upperTriangle = glm::vec3(v.x * v.y, v.x * v.z, v.y * v.z); return m; }
		explicit operator glm::mat3() const {
			glm::mat3 m;
			m[0][0] = diag[0]; m[1][1] = diag[1]; m[2][2] = diag[2];
			m[0][1] = m[1][0] = upperTriangle[0]; m[0][2] = m[2][0] = upperTriangle[1]; m[1][2] = m[2][1] = upperTriangle[2];
			return m;
		}
	};
}
