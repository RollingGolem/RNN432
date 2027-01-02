#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>

using Count = int64_t;
constexpr int D = 6;
using Row = double[D];
struct Net {
    double a[16], r[16][16], o[10][16];
};
struct Law {
    Row v[10], all[D], tail[D];
    double cut, scale[2], mass, shift[2][2];
};
struct Path {
    int type, rank[10], stop, pair, target, reuse;
};
// After each input these are the forms driving the next step, or the ten score forms at the end.
struct State {
    Row h[16];
};
static_assert(sizeof(Path) == 15 * sizeof(int) && sizeof(Law) == 140 * sizeof(double));

// Race the positive and negative exponentials, one phase on each side at a time.
// Duplicating phase i gives E[e_i 1{z.e>0}]. By parts, the coefficient of e_i
// in the best linear projection of ReLU(z.e) is z_i times this probability.
struct Race {
    const double* z;
    int p[12], q[12], m = 0, n = 0;
    double up = 0, dn = 0;
    void phase(int i) {
        if (z[i] > 0) {
            p[m++] = i;
            up += z[i];
        }
        if (z[i] < 0) {
            q[n++] = i;
            dn -= z[i];
        }
    }
    Race(const double* x, const int* end) : z(x) {
        for (int k = 0, j = 0; j < 10; k++)
            for (; j < end[k]; j++) phase(k);
    }
    double prob(Count& work, double* dup = nullptr) const {
        if (!m || !n) return m > 0;
        double win[12][12], a[13] = {1}, b[12], s = 0;
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double& x = win[i][j];
                if (j && q[j] == q[j - 1]) x = win[i][j - 1];
                else if (i && p[i] == p[i - 1]) x = win[i - 1][j];
                else {
                    x = -z[q[j]] / (z[p[i]] - z[q[j]]);
                    work++;
                }
                double go = a[j] * x;
                a[j + 1] += a[j] - go;
                a[j] = go;
            }
            b[i] = a[n];
            s += a[n];
            a[n] = 0;
        }
        work += m * n;
        // The extra phase races what was still left when its side ran out.
        if (dup) {
            std::fill_n(dup, D, s);
            for (int i = 0; i < m; i++)
                if (!i || p[i] != p[i - 1]) {
                    double f = 0;
                    for (int j = 0; j < n; j++) f = (f + a[j]) * (1 - win[i][j]);
                    dup[p[i]] += f;
                    work += n;
                }
            for (int j = 0; j < n; j++)
                if (!j || q[j] != q[j - 1]) {
                    double f = 0;
                    for (int i = 0; i < m; i++) f = (f + b[i]) * win[i][j];
                    dup[q[j]] -= f;
                    work += m;
                }
        }
        return s;
    }
};

struct Propagate {
    const Net& w;
    Count work = 0;
    bool fine = false;
    const Law* law = nullptr;
    const int* end = nullptr;
    int dim = 0;
    double first[2][16]{};
    State drive[10]{}, start[10]{};

    void prepare(int type, const Law& d, const int* ends) {
        law = &d;
        end = ends;
        dim = int(std::count_if(end, end + D, [](int j) { return j > 0; }));
        fine = type >= 22;
        if (fine) type = 4 + (type - 22) / 72;
        for (int r = 0; r < 10; r++)
            for (int j = 0; j < dim; j++)
                for (int k = 0; k < 16; k++) {
                    if (d.v[r][j] == 0) {
                        drive[r].h[k][j] = start[r].h[k][j] = 0;
                        continue;
                    }
                    drive[r].h[k][j] = w.a[k] * d.v[r][j];
                    start[r].h[k][j] = first[r < type / 2][k] * d.v[r][j];
                    work += 2;
                }
    }
    // Change to the gap range's coordinates to project an open switch. Undo the change for the next step.
    void gate(double* z, int part, bool preserve) {
        Row x;
        if (part < 0 || z[0] == 0) std::copy_n(z, dim, x);
        else {
            double shift = part == 1 ? law->cut * z[0] : 0;
            x[0] = law->scale[part] * z[0];
            for (int j = 1; j < dim; j++) x[j] = z[j] + shift;
            work += 1 + (part == 1);
        }
        Race r(x, end);
        if (r.m && r.n) {
            work++;
            // Project when the weaker side exceeds one tenth of the total absolute drive.
            if (9 * std::min(r.up, r.dn) > std::max(r.up, r.dn)) {
                Row dup;
                r.prob(work, dup);
                z[0] *= dup[0];
                double shift = part == 1 ? law->cut * z[0] : 0;
                for (int j = 1; j < dim; j++) z[j] = x[j] * dup[j] - shift;
                work += dim + (part == 1);
                // The residual power is E[z ReLU(z)] minus the power of its projection.
                // In the check only, restore that power without changing the mean.
                if (preserve) {
                    double sum = 0, norm = 0, dot = 0;
                    for (int j = 0, h = 0; j < dim; j++) {
                        double zz = z[j] * z[j], zx = z[j] * x[j];
                        for (; h < end[j]; h++) {
                            sum += z[j];
                            norm += zz;
                            dot += zx;
                        }
                    }
                    double mu = sum / (r.m + r.n);
                    double lost = (r.up - r.dn - sum) * sum + dot - norm;
                    double spread = norm - sum * mu;
                    work += 2 * dim + 3;
                    if (spread > 0 && lost > 0) {
                        double f = std::sqrt(1 + lost / spread);
                        for (int j = 0; j < dim; j++)
                            if (x[j] != 0) z[j] = mu + f * (z[j] - mu);
                        work += dim + 2;
                    }
                }
                return;
            }
        }
        if (r.up <= r.dn) std::fill_n(z, dim, 0.);
    }
    void step(State* s, const Path& p, int t, int count, bool prefix, bool check = false) {
        State next[4]{};
        for (int r = 0; r < count; r++) {
            int rank = p.rank[t];
            if (r >= 2 && t == p.stop) rank = 2 * (p.type % 2) + 1 - rank;
            bool closed = prefix && p.type >= 4 && !check;
            if (!t) {
                s[r] = start[rank];
                if (closed)
                    for (auto& h : s[r].h) h[0] = 0;
                continue;
            }
            for (int k = 0; k < 16; k++) {
                for (int j = closed; j < dim; j++) s[r].h[k][j] += drive[rank].h[k][j];
                gate(s[r].h[k], prefix ? -1 : r % 2, check && r == 1);
            }
        }
        if (!t) return;
        // Share each distinct coefficient times a weight column across the two orders and gap ranges.
        int size = t == 9 ? 10 : 16;
        for (int k = 0; k < 16; k++)
            for (int j = 0; j < dim; j++) {
                unsigned left = (1 << count) - 1;
                while (left) {
                    int r = __builtin_ctz(left);
                    left &= left - 1;
                    double a = s[r].h[k][j];
                    if (a == 0) continue;
                    unsigned same = 1 << r;
                    for (int l = r + 1; l < count; l++)
                        if (a == s[l].h[k][j]) same |= 1 << l;
                    left &= ~same;
                    double term[16];
                    for (int i = 0; i < size; i++) term[i] = (check && t == 9 && p.rank[i] >= 3) ? 0 : a * (t == 9 ? w.o[i][k] : w.r[i][k]);
                    work += check && t == 9 ? 3 : size;
                    for (; same; same &= same - 1) {
                        auto& h = next[__builtin_ctz(same)].h;
                        for (int i = 0; i < size; i++) h[i][j] += term[i];
                    }
                }
            }
        std::copy_n(next, count, s);
    }
    // Integral of a score half-space with the quadratic angular weight.
    double mass(const double* z, const Row* B, double whole) {
        Race r(z, end);
        if (!r.n) return whole; // an identically tied rival also defeats a strict win
        if (!r.m) return 0;
        Row dup, v, tol;
        double s = r.prob(work, dup), val = 0;
        for (int i = 0; i < dim; i++) {
            v[i] = dup[i] * z[i];
            val += B[i][i] * dup[i];
            tol[i] = 1e-7 * std::abs(z[i]);
            work += 3;
            for (int j = 0; j < i; j++) {
                // Two extra phases by partial fractions, falling back to the race at a repeated pole.
                double q;
                if (!z[i] && !z[j]) q = s;
                else if (std::abs(z[i] - z[j]) > tol[i] + tol[j]) q = (v[i] - v[j]) / (z[i] - z[j]);
                else {
                    Race pair = r;
                    pair.phase(i);
                    pair.phase(j);
                    q = pair.prob(work);
                }
                val += B[i][j] * q;
                work += 2;
            }
        }
        return std::clamp(val, 0., whole);
    }
    // In a refined cone carry the linear part of each rival's indicator. Its inner product with the
    // accumulated one corrects the independent union. The Dirichlet covariance gives the factor 11/10.
    double combined(const State& s, int right, int part) {
        double den = part ? law->mass : 1 - law->mass;
        double prob[9]{};
        Row slopes[9]{};
        int n = 0;
        for (int k = 0; k < 10; k++) {
            if (k == right) continue;
            Row z, x;
            for (int j = 0; j < dim; j++) z[j] = s.h[k][j] - s.h[right][j];
            Race whole(z, end);
            if (!whole.n) return den;
            double full = part ? 0 : whole.prob(work);
            double dx = z[0] * law->cut;
            work++;
            for (int j = 0; j < dim; j++) x[j] = z[j] + dx;
            double far = law->mass * Race(x, end).prob(work);
            work++;
            double a = (part ? far : full - far) / den;
            work++;
            if (a <= 0) continue;
            if (a >= 1) return den;
            prob[n] = a;
            z[0] *= law->scale[part];
            work++;
            if (part)
                for (int j = 1; j < dim; j++) z[j] += dx;
            Race r(z, end);
            if (r.n && r.m) {
                Row dup;
                double p = r.prob(work, dup);
                for (int j = 0; j < dim; j++) slopes[n][j] = dup[j] - p;
            }
            n++;
        }
        double f = 0;
        Row b{};
        for (int i = 0; i < n; i++) {
            int k = int(std::max_element(prob + i, prob + n) - prob);
            std::swap(prob[i], prob[k]);
            std::swap(slopes[i], slopes[k]);
            double a = prob[i], cov = 0;
            for (int j = 0, h = 0; j < dim; j++) {
                double dot = b[j] * slopes[i][j];
                for (; h < end[j]; h++) cov += dot;
                b[j] = (1 - a) * b[j] + (1 - f) * slopes[i][j];
                work += 3;
            }
            f = std::clamp(f + (1 - f) * a - 1.1 * cov, std::max(f, a), std::min(1., f + a));
            work += 2;
        }
        work++;
        return den * f;
    }
    double error(const State& s, int right, int part) {
        if (fine) return combined(s, right, part);
        double den = part < 0 ? 1 : part ? law->mass : 1 - law->mass;
        double f = 0;
        for (int k = 0; k < 10; k++) {
            if (k == right) continue;
            Row z;
            for (int j = 0; j < dim; j++) z[j] = s.h[k][j] - s.h[right][j];
            double a = part == 1 ? 0 : mass(z, law->all, 1);
            if (part >= 0) {
                double dx = z[0] * law->cut;
                work++;
                for (int j = 0; j < dim; j++) z[j] += dx;
                double far = mass(z, law->tail, law->mass);
                a = part ? far : std::clamp(a - far, 0., den);
            }
            if (a >= den) return den;
            f += a * (1 - f / den);
            work += 2; // conditional independence of rival wins
        }
        return f;
    }
    // Before the later leader arrives, opening the gap only shifts the other two leading spacings.
    double apply(const Path& p, State* prefix) {
        int b = p.stop;
        for (int t = p.reuse; t < b; t++) {
            prefix[t + 1] = prefix[t];
            step(&prefix[t + 1], p, t, 1, true);
        }
        if (b == 10) return error(prefix[10], p.target, -1);
        State v[4];
        int k = p.type % 2, earlier = (fine || p.type == 5) ? 0 : k + 1 - p.rank[b];
        for (int sw = 0; sw <= p.pair; sw++) {
            State& base = v[2 * sw];
            base = prefix[b];
            for (int j = 0; j < 2; j++) {
                double g = law->shift[earlier ^ sw][j];
                if (g) {
                    for (auto& a : base.h) a[0] += g * a[j + 1];
                    work += 16;
                }
            }
            v[2 * sw + 1] = base;
        }
        int count = 2 + 2 * p.pair;
        for (int t = b; t < 10; t++) step(v, p, t, count, false);
        double sum = 0;
        int other = p.target;
        if (p.pair) other = int(std::find(p.rank, p.rank + 10, 2 * k) - p.rank);
        for (int r = 0; r < count; r++) sum += error(v[r], r < 2 ? p.target : other, r % 2);
        return sum;
    }
    void init() {
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++) first[w.a[j] > 0][i] += w.r[i][j] * w.a[j];
        work += 256;
    }
    // Ten rotations for each kind of leading gap at five positives. Refine when the RMS change
    // of the two leading margins exceeds their within-cone spread divided by sqrt(20).
    double sensitivity(const int (*ends)[D], const Law* l, const int (*order)[10]) {
        double change = 0, spread = 0;
        for (int i = 0; i < 20; i++) {
            Path p{};
            p.type = 10 + i / 10;
            if (i % 10 == 0) prepare(p.type, l[p.type], ends[p.type]);
            std::copy_n(order[i], 10, p.rank);
            int q = int(std::find(p.rank, p.rank + 10, 1) - p.rank);
            State s[2]{};
            for (int t = 0; t < 10; t++) step(s, p, t, 2, true, true);
            for (int k = 0; k < 10; k++)
                if (p.rank[k] == 0 || p.rank[k] == 2) {
                    double mean = 0, diff = 0;
                    for (int j = 0, h = 0; j < dim; j++) {
                        double a = s[0].h[q][j] - s[0].h[k][j];
                        double d = s[1].h[q][j] - s[1].h[k][j] - a;
                        double aa = a * a, dd = d * d;
                        work += 2;
                        for (; h < end[j]; h++) {
                            mean += a;
                            diff += d;
                            spread += aa;
                            change += dd;
                        }
                    }
                    spread -= mean * mean / 10;
                    change += diff * diff;
                    work += 3;
                }
        }
        work++;
        return 20 * change - spread;
    }
    double solve(const int (*ends)[D], const Law* l, int n, const Path* path, const double* p) {
        State prefix[11]{};
        double sum = 0;
        for (int j = 0; j < n; j++) {
            int k = path[j].type;
            if (!j || k != path[j - 1].type) prepare(k, l[k], ends[k]);
            sum += p[j] * apply(path[j], prefix);
            work++;
        }
        return std::clamp(1 - sum, 0., 1.);
    }
};
extern "C" Count solve(int m, const Net* w, const int (*ends)[D], const Law* l, int n, const Path* path, const double* p, double* out,
                       double* risk, const int (*order)[10], int fine) {
    Count work = 0;
#pragma omp parallel for reduction(+ : work) num_threads(std::min(m, 16))
    for (int i = 0; i < m; i++) {
        Propagate calc{w[i]};
        calc.init();
        risk[i] = fine ? 0 : calc.sensitivity(ends, l, order);
        out[i] = risk[i] > 0 ? 0 : calc.solve(ends, l, n, path, p);
        work += calc.work;
    }
    return work;
}
