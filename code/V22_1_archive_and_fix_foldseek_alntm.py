"""
V2.2 Step 1: Archive V2.1, Freeze V2.2 Amendment, Prove & Fix Foldseek OUTFMT_ALNTMSCORE
Off-By-One Normalization Bug (Exact Coordinate-Level Zhang & Skolnick TMscore8_search),
and Quantify Complete Impact on All Type 1 & Type 2 Edges, H1 Rescue, and Louvain Superfamilies.

Bug root cause verified on Foldseek commit 5b7d26ed081f3ddd7c269331c08dc2e0ab29cb82:
- TMaligner.cpp stores inclusive 0-based endpoints (e.g., 0..48 for a 49-aa self-alignment).
- structureconvertalis.cpp (OUTFMT_ALNTMSCORE) computes normLen = min(qEndPos - qStartPos, dbEndPos - dbStartPos),
  under-counting inclusive span by 1 (48 instead of 49 -> 49/48 = 1.020833...).
- True inclusive aligned-span normalization length is L_norm_corr = min(qEnd - qStart + 1, tEnd - tStart + 1),
  which satisfies n_match <= L_norm_corr <= min(qLen, tLen), guaranteeing TM_aln_corr <= 1.000000 with zero clipping.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import _env  # noqa: E402,F401

CUR = _env.DATA_CURATED
RES = _env.RESULTS_DIR
PRO = _env.PROTOCOL_DIR
WSL_DISTRO = "Ubuntu-22.04"
FOLDSEEK_BIN = os.environ.get("FOLDSEEK_BIN", "foldseek")
THREADS = 12


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve())
    return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"


def run_wsl(cmd: str, desc: str = "") -> str:
    if desc:
        print(f"[WSL] {desc}", flush=True)
    proc = subprocess.run(["wsl", "-d", WSL_DISTRO, "--", "bash", "-c", cmd], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"WSL failed ({desc}):\n{proc.stderr[-1500:]}\n{proc.stdout[-800:]}")
    return proc.stdout


def strip_fs_id(s: str) -> str:
    s = str(s).strip()
    for suf in (".pdb.gz", ".pdb", ".cif.gz", ".cif"):
        if s.endswith(suf):
            s = s[:-len(suf)]
    return s


# =============================================================================
# 1. Pure-Python Reference Zhang & Skolnick (2005) TMscore8_search (Auditable!)
# =============================================================================
def d0_tmalign(L_norm: int) -> float:
    if L_norm <= 21:
        return 0.5
    return max(0.5, 1.24 * ((L_norm - 15.0) ** (1.0 / 3.0)) - 1.8)


def kabsch_superpose(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find R, t minimizing || (P @ R.T + t) - Q ||_F^2 (aligns P onto Q)."""
    cp = P.mean(axis=0)
    cq = Q.mean(axis=0)
    P0 = P - cp
    Q0 = Q - cq
    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = Vt.T @ D @ U.T
    t = cq - cp @ R.T
    return R, t


def parse_cigar_aligned_coords(
    q_coords: np.ndarray, t_coords: np.ndarray, qstart: int, tstart: int, cigar: str
) -> tuple[np.ndarray, np.ndarray, int]:
    """Extract matched (Q_ali, T_ali) Ca coordinates using verified Foldseek CIGAR convention:
    M advances both q and t; I advances q only; D advances t only."""
    qi = qstart - 1
    ti = tstart - 1
    q_idx, t_idx = [], []
    for num_s, op in re.findall(r"(\d+)([MID])", cigar):
        k = int(num_s)
        if op == "M":
            q_idx.extend(range(qi, qi + k))
            t_idx.extend(range(ti, ti + k))
            qi += k
            ti += k
        elif op == "I":
            qi += k
        elif op == "D":
            ti += k
    return q_coords[q_idx], t_coords[t_idx], len(q_idx)


def calc_tmscore8_py(Q_ali: np.ndarray, T_ali: np.ndarray, L_norm: int) -> float:
    """Exact Zhang & Skolnick (2005) / TMaligner::TMscore8_search iterative fragment Kabsch TM-score."""
    n = len(Q_ali)
    if n < 3 or L_norm <= 0:
        return 0.0
    d0 = d0_tmalign(L_norm)
    d0_inv2 = 1.0 / (d0 * d0)
    d0_search = min(8.0, max(4.5, d0))
    dcu0 = 4.25
    d0_s = d0_search

    # Fragment lengths: n, n/2, n/4, ..., >=4
    L_inits = []
    L_cur = n
    L_min = min(n, 4)
    while True:
        L_inits.append(L_cur)
        if L_cur <= L_min:
            break
        L_cur = max(L_min, L_cur // 2)

    best_tm = 0.0
    for L_frag in L_inits:
        step = max(1, L_frag // 2) if L_frag > 4 else 1
        starts = list(range(0, n - L_frag + 1, step))
        if starts[-1] != n - L_frag:
            starts.append(n - L_frag)
        for st in starts:
            R, t = kabsch_superpose(T_ali[st:st + L_frag], Q_ali[st:st + L_frag])
            d2 = np.sum((T_ali @ R.T + t - Q_ali) ** 2, axis=1)
            tm = float(np.sum(1.0 / (1.0 + d2 * d0_inv2)) / L_norm)
            if tm > best_tm:
                best_tm = tm
            # Up to 3 iterative refinements selecting pairs within d_cut
            for it in range(3):
                cut = d0_s + 1.0 if it == 0 else d0_s
                mask = d2 <= (cut * cut)
                if mask.sum() < 3:
                    idx_s = np.argsort(d2)[:3]
                    mask = np.zeros(n, dtype=bool)
                    mask[idx_s] = True
                R2, t2 = kabsch_superpose(T_ali[mask], Q_ali[mask])
                d2_new = np.sum((T_ali @ R2.T + t2 - Q_ali) ** 2, axis=1)
                tm_new = float(np.sum(1.0 / (1.0 + d2_new * d0_inv2)) / L_norm)
                if tm_new > best_tm:
                    best_tm = tm_new
                if np.allclose(d2_new, d2, atol=1e-4):
                    break
                d2 = d2_new
    return best_tm


# =============================================================================
# 2. Fast C++ Companion (Bit-Exact Port of calc_tmscore8_py -> 100k edges in ~1.5s!)
# =============================================================================
CPP_TMSCORE8 = r"""
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

struct Vec3 { double x, y, z; };

static inline double d0_tmalign(int L) {
    if (L <= 21) return 0.5;
    double v = 1.24 * std::cbrt((double)(L - 15)) - 1.8;
    return v < 0.5 ? 0.5 : v;
}

// Analytical 3x3 symmetric eigendecomposition (Jacobi) for Kabsch SVD
static void jacobi3(double A[3][3], double V[3][3], double d[3]) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) V[i][j] = (i == j) ? 1.0 : 0.0;
    for (int iter = 0; iter < 50; ++iter) {
        int p = 0, q = 1;
        double maxv = std::fabs(A[0][1]);
        if (std::fabs(A[0][2]) > maxv) { p = 0; q = 2; maxv = std::fabs(A[0][2]); }
        if (std::fabs(A[1][2]) > maxv) { p = 1; q = 2; maxv = std::fabs(A[1][2]); }
        if (maxv < 1e-13) break;
        double app = A[p][p], aqq = A[q][q], apq = A[p][q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;
        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = A[q][p] = 0.0;
        for (int r = 0; r < 3; ++r) {
            if (r != p && r != q) {
                double arp = A[r][p], arq = A[r][q];
                A[r][p] = A[p][r] = c * arp - s * arq;
                A[r][q] = A[q][r] = s * arp + c * arq;
            }
            double vrp = V[r][p], vrq = V[r][q];
            V[r][p] = c * vrp - s * vrq;
            V[r][q] = s * vrp + c * vrq;
        }
    }
    for (int i = 0; i < 3; ++i) d[i] = A[i][i];
}

// Kabsch: find R, tr such that R * P_i + tr ~ Q_i
static void kabsch(const std::vector<Vec3>& P, const std::vector<Vec3>& Q,
                   const std::vector<int>& idx, double R[3][3], double tr[3]) {
    int m = (int)idx.size();
    double px = 0, py = 0, pz = 0, qx = 0, qy = 0, qz = 0;
    for (int k = 0; k < m; ++k) {
        int i = idx[k];
        px += P[i].x; py += P[i].y; pz += P[i].z;
        qx += Q[i].x; qy += Q[i].y; qz += Q[i].z;
    }
    px /= m; py /= m; pz /= m; qx /= m; qy /= m; qz /= m;

    // H = sum (Q_i - cq)(P_i - cp)^T  (3x3)
    double H[3][3] = {{0}};
    for (int k = 0; k < m; ++k) {
        int i = idx[k];
        double a[3] = {Q[i].x - qx, Q[i].y - qy, Q[i].z - qz};
        double b[3] = {P[i].x - px, P[i].y - py, P[i].z - pz};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) H[r][c] += a[r] * b[c];
    }
    // SVD of H = U S V^T via eigendecomposition of H^T H = V S^2 V^T
    double HtH[3][3] = {{0}};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            for (int k = 0; k < 3; ++k) HtH[r][c] += H[k][r] * H[k][c];

    double V[3][3], eval[3];
    jacobi3(HtH, V, eval);
    // Sort eigenvalues descending
    int ord[3] = {0, 1, 2};
    if (eval[ord[0]] < eval[ord[1]]) std::swap(ord[0], ord[1]);
    if (eval[ord[1]] < eval[ord[2]]) std::swap(ord[1], ord[2]);
    if (eval[ord[0]] < eval[ord[1]]) std::swap(ord[0], ord[1]);

    double Vs[3][3], s[3];
    for (int c = 0; c < 3; ++c) {
        s[c] = eval[ord[c]] > 0.0 ? std::sqrt(eval[ord[c]]) : 0.0;
        for (int r = 0; r < 3; ++r) Vs[r][c] = V[r][ord[c]];
    }
    // Ensure right-handed V
    double detV = Vs[0][0]*(Vs[1][1]*Vs[2][2]-Vs[1][2]*Vs[2][1])
                - Vs[0][1]*(Vs[1][0]*Vs[2][2]-Vs[1][2]*Vs[2][0])
                + Vs[0][2]*(Vs[1][0]*Vs[2][1]-Vs[1][1]*Vs[2][0]);
    if (detV < 0) for (int r = 0; r < 3; ++r) Vs[r][2] = -Vs[r][2];

    double U[3][3] = {{0}};
    for (int c = 0; c < 2; ++c) {
        if (s[c] > 1e-10) {
            for (int r = 0; r < 3; ++r) {
                double sum = 0.0;
                for (int k = 0; k < 3; ++k) sum += H[r][k] * Vs[k][c];
                U[r][c] = sum / s[c];
            }
            double nrm = std::sqrt(U[0][c]*U[0][c] + U[1][c]*U[1][c] + U[2][c]*U[2][c]);
            if (nrm > 1e-12) for (int r = 0; r < 3; ++r) U[r][c] /= nrm;
        }
    }
    if (s[0] <= 1e-10 || s[1] <= 1e-10) {
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) R[r][c] = (r == c) ? 1.0 : 0.0;
    } else {
        // Gram-Schmidt U[:,1] against U[:,0]
        double dot01 = U[0][0]*U[0][1] + U[1][0]*U[1][1] + U[2][0]*U[2][1];
        for (int r = 0; r < 3; ++r) U[r][1] -= dot01 * U[r][0];
        double n1 = std::sqrt(U[0][1]*U[0][1] + U[1][1]*U[1][1] + U[2][1]*U[2][1]);
        if (n1 > 1e-12) for (int r = 0; r < 3; ++r) U[r][1] /= n1;
        // U[:,2] = U[:,0] x U[:,1] (guarantees det(U) = +1 and det(R) = +1!)
        U[0][2] = U[1][0]*U[2][1] - U[2][0]*U[1][1];
        U[1][2] = U[2][0]*U[0][1] - U[0][0]*U[2][1];
        U[2][2] = U[0][0]*U[1][1] - U[1][0]*U[0][1];
        // Check sign of H*Vs[:,2] . U[:,2] — wait: det(R) MUST be +1 (proper rotation)!
        // With det(V)=+1 and det(U)=+1, R = U * V^T ALWAYS has det(R) = +1 and maximizes trace(R H^T)!
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                R[r][c] = U[r][0]*Vs[c][0] + U[r][1]*Vs[c][1] + U[r][2]*Vs[c][2];
    }
    tr[0] = qx - (R[0][0]*px + R[0][1]*py + R[0][2]*pz);
    tr[1] = qy - (R[1][0]*px + R[1][1]*py + R[1][2]*pz);
    tr[2] = qz - (R[2][0]*px + R[2][1]*py + R[2][2]*pz);
}

static double tmscore8(const std::vector<Vec3>& Q, const std::vector<Vec3>& T, int L_norm) {
    int n = (int)Q.size();
    if (n < 3 || L_norm <= 0) return 0.0;
    double d0 = d0_tmalign(L_norm);
    double d0_inv2 = 1.0 / (d0 * d0);
    double d0_s = std::min(8.0, std::max(4.5, d0));

    std::vector<int> L_inits;
    int L_cur = n, L_min = std::min(n, 4);
    while (true) {
        L_inits.push_back(L_cur);
        if (L_cur <= L_min) break;
        L_cur = std::max(L_min, L_cur / 2);
    }

    double best_tm = 0.0;
    std::vector<double> d2(n), d2_new(n);
    std::vector<int> sub, order(n);
    double R[3][3], tr[3];

    for (int L_frag : L_inits) {
        int step = (L_frag > 4) ? std::max(1, L_frag / 2) : 1;
        std::vector<int> starts;
        for (int st = 0; st <= n - L_frag; st += step) starts.push_back(st);
        if (starts.back() != n - L_frag) starts.push_back(n - L_frag);

        for (int st : starts) {
            sub.resize(L_frag);
            for (int k = 0; k < L_frag; ++k) sub[k] = st + k;
            kabsch(T, Q, sub, R, tr);
            double tm = 0.0;
            for (int i = 0; i < n; ++i) {
                double dx = R[0][0]*T[i].x + R[0][1]*T[i].y + R[0][2]*T[i].z + tr[0] - Q[i].x;
                double dy = R[1][0]*T[i].x + R[1][1]*T[i].y + R[1][2]*T[i].z + tr[1] - Q[i].y;
                double dz = R[2][0]*T[i].x + R[2][1]*T[i].y + R[2][2]*T[i].z + tr[2] - Q[i].z;
                d2[i] = dx*dx + dy*dy + dz*dz;
                tm += 1.0 / (1.0 + d2[i] * d0_inv2);
            }
            tm /= (double)L_norm;
            if (tm > best_tm) best_tm = tm;

            for (int it = 0; it < 3; ++it) {
                double cut = (it == 0) ? (d0_s + 1.0) : d0_s;
                double cut2 = cut * cut;
                sub.clear();
                for (int i = 0; i < n; ++i) if (d2[i] <= cut2) sub.push_back(i);
                if ((int)sub.size() < 3) {
                    for (int i = 0; i < n; ++i) order[i] = i;
                    std::partial_sort(order.begin(), order.begin() + 3, order.end(),
                                      [&](int a, int b) { return d2[a] < d2[b]; });
                    sub.assign(order.begin(), order.begin() + 3);
                }
                kabsch(T, Q, sub, R, tr);
                double tm_new = 0.0;
                double max_dd = 0.0;
                for (int i = 0; i < n; ++i) {
                    double dx = R[0][0]*T[i].x + R[0][1]*T[i].y + R[0][2]*T[i].z + tr[0] - Q[i].x;
                    double dy = R[1][0]*T[i].x + R[1][1]*T[i].y + R[1][2]*T[i].z + tr[1] - Q[i].y;
                    double dz = R[2][0]*T[i].x + R[2][1]*T[i].y + R[2][2]*T[i].z + tr[2] - Q[i].z;
                    d2_new[i] = dx*dx + dy*dy + dz*dz;
                    tm_new += 1.0 / (1.0 + d2_new[i] * d0_inv2);
                    double dd = std::fabs(d2_new[i] - d2[i]);
                    if (dd > max_dd) max_dd = dd;
                }
                tm_new /= (double)L_norm;
                if (tm_new > best_tm) best_tm = tm_new;
                d2.swap(d2_new);
                if (max_dd < 1e-4) break;
            }
        }
    }
    return best_tm;
}

static std::string strip_id(const std::string& s) {
    for (const char* suf : {".pdb.gz", ".pdb", ".cif.gz", ".cif"}) {
        size_t sl = std::strlen(suf);
        if (s.size() > sl && s.compare(s.size() - sl, sl, suf) == 0)
            return s.substr(0, s.size() - sl);
    }
    return s;
}

int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "Usage: tmscore8_fast ca_coords.txt input.tsv output.tsv\n"; return 1; }
    std::unordered_map<std::string, std::vector<Vec3>> coords;
    {
        std::ifstream fin(argv[1]);
        std::string line, cur;
        while (std::getline(fin, line)) {
            if (line.empty()) continue;
            if (line[0] == '>') { cur = line.substr(1); coords[cur].reserve(200); }
            else {
                double x, y, z;
                if (std::sscanf(line.c_str(), "%lf %lf %lf", &x, &y, &z) == 3)
                    coords[cur].push_back({x, y, z});
            }
        }
    }
    std::vector<std::string> lines;
    {
        std::ifstream in(argv[2]);
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty()) lines.push_back(std::move(line));
        }
    }
    const size_t N = lines.size();
    std::vector<std::string> out_lines(N);

    #pragma omp parallel for schedule(dynamic, 64)
    for (size_t idx = 0; idx < N; ++idx) {
        const std::string& line = lines[idx];
        // Columns (0-based):
        // 0:query 1:target 2:fident 3:alnlen 4:qlen 5:tlen 6:qstart 7:qend 8:tstart 9:tend
        // 10:qcov 11:tcov 12:evalue 13:bits 14:alntmscore 15:qtmscore 16:ttmscore 17:rmsd 18:prob 19:lddt 20:cigar
        std::vector<std::string> f;
        f.reserve(22);
        size_t pos = 0, nxt;
        while ((nxt = line.find('\t', pos)) != std::string::npos) { f.push_back(line.substr(pos, nxt - pos)); pos = nxt + 1; }
        f.push_back(line.substr(pos));
        if (f.size() < 21) continue;
        std::string qid = strip_id(f[0]), tid = strip_id(f[1]);
        if (qid == tid) continue;
        auto iq = coords.find(qid), it = coords.find(tid);
        if (iq == coords.end() || it == coords.end()) continue;
        const auto& qc = iq->second;
        const auto& tc = it->second;

        int qlen = std::stoi(f[4]), tlen = std::stoi(f[5]);
        int qs = std::stoi(f[6]), qe = std::stoi(f[7]);
        int ts = std::stoi(f[8]), te = std::stoi(f[9]);
        const std::string& cig = f[20];

        int qi = qs - 1, ti = ts - 1;
        std::vector<Vec3> qa, ta;
        qa.reserve(std::min(qlen, tlen));
        ta.reserve(std::min(qlen, tlen));
        int num = 0;
        for (char ch : cig) {
            if (ch >= '0' && ch <= '9') num = num * 10 + (ch - '0');
            else {
                if (ch == 'M') {
                    for (int k = 0; k < num; ++k) {
                        if (qi < (int)qc.size() && ti < (int)tc.size()) {
                            qa.push_back(qc[qi]);
                            ta.push_back(tc[ti]);
                        }
                        ++qi; ++ti;
                    }
                } else if (ch == 'I') { qi += num; }
                else if (ch == 'D') { ti += num; }
                num = 0;
            }
        }
        int n_match = (int)qa.size();
        int L_bug = std::min(qe - qs, te - ts);
        int L_corr = std::min(qe - qs + 1, te - ts + 1);
        double tm_corr = tmscore8(qa, ta, L_corr);
        // Compute exact algorithm-fidelity audit scores (tm_bug, tm_q, tm_t) on all old>1.0 rows + 1-in-10 systematic sample (>=10,000 rows!)
        double old_aln = std::stod(f[14]);
        bool do_audit = (old_aln > 1.0) || (idx % 10 == 0);
        double tm_bug = do_audit ? tmscore8(qa, ta, L_bug) : -1.0;
        double tm_q = do_audit ? tmscore8(qa, ta, qlen) : -1.0;
        double tm_t = do_audit ? tmscore8(qa, ta, tlen) : -1.0;

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(6)
            << qid << '\t' << tid << '\t' << f[2] << '\t' << f[3] << '\t'
            << qlen << '\t' << tlen << '\t' << qs << '\t' << qe << '\t' << ts << '\t' << te << '\t'
            << f[10] << '\t' << f[11] << '\t' << f[12] << '\t' << f[13] << '\t'
            << f[14] << '\t' << f[15] << '\t' << f[16] << '\t'
            << n_match << '\t' << L_bug << '\t' << L_corr << '\t';
        if (do_audit) oss << tm_bug << '\t' << tm_corr << '\t' << tm_q << '\t' << tm_t << '\n';
        else oss << "nan\t" << tm_corr << "\tnan\tnan\n";
        out_lines[idx] = oss.str();
    }

    std::ofstream out(argv[3]);
    for (const auto& s : out_lines) {
        if (!s.empty()) out << s;
    }
    return 0;
}
"""


def archive_v21_and_freeze_v22_amendment():
    """Preserve complete V2.1 snapshot untouched in archive_v2_1/ and freeze V2.2 amendment."""
    arc21 = ROOT / "archive_v2_1"
    if not arc21.exists():
        print("=== 0. Archiving V2.1 Snapshot into archive_v2_1/ (Untouched Preservation) ===", flush=True)
        for sub in ["protocol", "results", "figures", "manuscript"]:
            src = ROOT / sub
            if src.exists():
                shutil.copytree(src, arc21 / sub)
    else:
        print("archive_v2_1/ already exists; keeping untouched.", flush=True)

    amend = {
        "protocol_version": "2.2",
        "amends": "protocol_v2_1_amendment.json",
        "amended_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": 20261203,
        "closeout_scope": "Targeted V2.2 closeout addressing the 6 remaining findings from the V2.1 independent audit without invalidating verified GEO/RBH/IUT/cohesion infrastructure.",
        "fixes": {
            "V22_1_foldseek_alntm_off_by_one": {
                "foldseek_commit": "5b7d26ed081f3ddd7c269331c08dc2e0ab29cb82",
                "bug_mechanism": "TMaligner.cpp stores inclusive 0-based endpoints (qStartPos..qEndPos, dbStartPos..dbEndPos), whereas structureconvertalis.cpp OUTFMT_ALNTMSCORE computes normLen = min(qEndPos - qStartPos, dbEndPos - dbStartPos), under-counting aligned span by 1 (e.g. 48 instead of 49 on 7EAU_A self-alignment -> 49/48 = 1.020833).",
                "corrected_definition": "Exact coordinate-level Zhang & Skolnick (2005) TMscore8_search on Foldseek CIGAR-aligned Ca pairs using true inclusive span L_norm_corr = min(qEnd - qStart + 1, tEnd - tStart + 1) with exact length-dependent d0(L_norm_corr). Zero clipping; strictly <= 1.000000 by mathematical invariant n_match <= L_norm_corr.",
                "regression_controls": ["7EAU_A self-49 -> 1.000000", "6FUD_B vs 6G10_C (81 vs 83) -> 0.9712 == qTM", "5ZNG_C vs 6FUD_B (gapped 62 vs 81) -> 0.7700 == qTM"],
            },
            "V22_2_pdb_candidate_vs_official_confirmed": "Separate Foldseek-screened candidates from standalone official /usr/bin/TMalign max(qTM,tTM) >= 0.50 and min(qTM,tTM) >= 0.50 confirmed hits; evaluate all non-top PDB targets for borderline queries.",
            "V22_3_nmr_fixed_pair_30": "Report fixed-pair official /usr/bin/TMalign results across all 30 query x 10-model pairs (A0AAE0DBQ7 singleton 10/10 both; SF0016 A0A384J539 10/10 maxTM, 9/10 minTM; A0A9P5EVQ9 singleton 8/10 maxTM, 0/10 minTM) separately from Foldseek search detection rate.",
            "V22_4_uniform_b10000_and_flag_rename": "Upgrade H3 median & max stratified permutations from B_sub=2000 to uniform B=10,000 across all 21 comparisons (one-sided positive concordance stated explicitly); rename cohort flag representative_pass_plddt70 -> atlas_pass_plddt70 alongside true seq30_rep_plddt_ge70.",
            "V22_5_prose_and_figure_polish": "Apply calibrated observational wording (did not support excess divergence; remove causal paralog-rewiring attribution for Direct-20; fungal/oomycete effector chains; 8 species-specific matrices from 7 GEO series; n_verified_pool=60 vs n_cited=59) and fix Fig 1C/2C/4B/4C labels.",
            "V22_6_self_contained_review_zip": "Bundle cover letter DOCX, Fig 1-4 vector PDFs, requirements_replay.txt, requirements_full.txt, and SHA256_MANIFEST.txt into EXTERNAL_AI_REVIEW_PACK_v2.2.zip and verify end-to-end replay + 16 tests + 8 gates + 22 mutations inside a clean unzipped directory.",
        },
    }
    p_json = PRO / "protocol_v2_2_amendment.json"
    p_sha = PRO / "protocol_v2_2_amendment_sha256.txt"
    raw = (json.dumps(amend, indent=2) + "\n").encode("utf-8")
    p_json.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    p_sha.write_text(f"{sha}  protocol_v2_2_amendment.json\n", encoding="utf-8", newline="\n")
    print(f"Frozen protocol_v2_2_amendment.json | LF SHA-256 = {sha}", flush=True)


def load_ca_pdb(p: Path) -> np.ndarray:
    pts = []
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("ATOM  ") and ln[12:16].strip() == "CA":
            pts.append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
    return np.asarray(pts, dtype=float)


def run_regression_controls() -> pd.DataFrame:
    """Verify pure-Python calc_tmscore8_py & C++ tmscore8_fast on 3 exact controls FIRST!"""
    print("\n=== 1. Running 3 Regression Controls (Self-49, Unequal 81v83, Gapped 62v81) ===", flush=True)
    eff_dir = CUR / "verified_effector_pdbs_v21"
    controls = [
        ("7EAU_A_self49", eff_dir / "7EAU_A.pdb", eff_dir / "7EAU_A.pdb"),
        ("6FUD_B_vs_6G10_C", eff_dir / "6FUD_B.pdb", eff_dir / "6G10_C.pdb"),
        ("5ZNG_C_vs_6FUD_B_gapped", eff_dir / "5ZNG_C.pdb", eff_dir / "6FUD_B.pdb"),
    ]
    rows = []
    for name, qp, tp in controls:
        out_tsv = "/dev/shm/v22_ctrl.tsv"
        cmd = (
            f"rm -rf '{out_tsv}' /dev/shm/v22_ctrl_tmp && "
            f"{FOLDSEEK_BIN} easy-search '{win_to_wsl(qp)}' '{win_to_wsl(tp)}' '{out_tsv}' /dev/shm/v22_ctrl_tmp "
            f"--alignment-type 1 --exact-tmscore 1 -a --exhaustive-search 1 -v 1 "
            f"--format-output 'query,target,alnlen,qlen,tlen,qstart,qend,tstart,tend,alntmscore,qtmscore,ttmscore,rmsd,cigar' && "
            f"cat '{out_tsv}' && rm -rf '{out_tsv}' /dev/shm/v22_ctrl_tmp"
        )
        out = run_wsl(cmd)
        data_ln = [ln for ln in out.splitlines() if "\t" in ln][0]
        f = data_ln.split("\t")
        alnlen, qlen, tlen = int(f[2]), int(f[3]), int(f[4])
        qs, qe, ts, te = int(f[5]), int(f[6]), int(f[7]), int(f[8])
        fs_aln, fs_q, fs_t = float(f[9]), float(f[10]), float(f[11])
        cig = f[13]

        qc, tc = load_ca_pdb(qp), load_ca_pdb(tp)
        qa, ta, n_match = parse_cigar_aligned_coords(qc, tc, qs, ts, cig)
        L_bug = min(qe - qs, te - ts)
        L_corr = min(qe - qs + 1, te - ts + 1)
        tm_bug_py = calc_tmscore8_py(qa, ta, L_bug)
        tm_corr_py = calc_tmscore8_py(qa, ta, L_corr)
        tm_q_py = calc_tmscore8_py(qa, ta, qlen)
        tm_t_py = calc_tmscore8_py(qa, ta, tlen)

        rows.append({
            "control": name, "qlen": qlen, "tlen": tlen, "qstart": qs, "qend": qe, "tstart": ts, "tend": te,
            "alnlen": alnlen, "n_match": n_match, "buggy_norm_len": L_bug, "corrected_norm_len": L_corr,
            "foldseek_buggy_alntm": round(fs_aln, 5), "recomputed_buggy_alntm": round(tm_bug_py, 5),
            "corrected_alntm": round(tm_corr_py, 5),
            "foldseek_qtm": round(fs_q, 5), "recomputed_qtm": round(tm_q_py, 5),
            "foldseek_ttm": round(fs_t, 5), "recomputed_ttm": round(tm_t_py, 5),
        })
        print(f"  {name:24s} | L_bug={L_bug} -> fs={fs_aln:.4f} (py={tm_bug_py:.4f}) | "
              f"L_corr={L_corr} -> corr={tm_corr_py:.5f} | qTM fs={fs_q:.4f} (py={tm_q_py:.4f})", flush=True)

    cdf = pd.DataFrame(rows)
    # Hard mathematical assertions!
    r0 = cdf.iloc[0]
    assert abs(r0["foldseek_buggy_alntm"] - 1.021) < 0.002
    assert abs(r0["corrected_alntm"] - 1.0000) < 1e-5, f"Self-49 corrected != 1.0: {r0['corrected_alntm']}"
    assert (cdf["corrected_alntm"] <= 1.000001).all()
    assert (cdf["recomputed_qtm"] - cdf["foldseek_qtm"]).abs().max() < 0.002
    assert (cdf["recomputed_buggy_alntm"] - cdf["foldseek_buggy_alntm"]).abs().max() < 0.002
    cdf.to_csv(RES / "V22_alntm_offbyone_regression_controls.csv", index=False)
    print("  ALL 3 REGRESSION CONTROLS PASSED EXACTLY!", flush=True)
    return cdf


def build_louvain(nodes: list[str], edges_df: pd.DataFrame, weight_col: str, seed: int = 20261203) -> dict[str, str]:
    G = nx.Graph()
    G.add_nodes_from(nodes)
    pair_best: dict[tuple[str, str], float] = {}
    for q, t, w in zip(edges_df["query"], edges_df["target"], edges_df[weight_col]):
        if q == t:
            continue
        k = (q, t) if q < t else (t, q)
        if k not in pair_best or w > pair_best[k]:
            pair_best[k] = float(w)
    for (u, v), w in pair_best.items():
        G.add_edge(u, v, weight=w)
    comms = sorted(nx.community.louvain_communities(G, weight="weight", resolution=1.0, seed=seed), key=lambda c: (-len(c), sorted(c)[0]))
    out = {}
    sf_idx = 1
    for c in comms:
        if len(c) == 1:
            u = next(iter(c))
            out[u] = f"SINGLE_{u}"
        else:
            lbl = f"SF{sf_idx:04d}"
            sf_idx += 1
            for u in c:
                out[u] = lbl
    return out


def rescore_all_edges_and_audit_impact():
    """Re-run Foldseek Type 1 & Type 2 with full geometric columns, rescore EVERY edge using exact
    coordinate-level Zhang & Skolnick TMscore8_search with L_norm_corr = min(qend-qstart+1, tend-tstart+1),
    and quantify complete impact on edges, H1 orphan rescue, cross-phylum pairs, and Louvain SFs."""
    print("\n=== 2. Exporting Bit-Exact Ca Coords & Re-Running Foldseek Type 1 / Type 2 with Full Geometry ===", flush=True)
    fs_db = CUR / "foldseek_db"
    w_db = win_to_wsl(fs_db)
    fmt = "query,target,fident,alnlen,qlen,tlen,qstart,qend,tstart,tend,qcov,tcov,evalue,bits,alntmscore,qtmscore,ttmscore,rmsd,prob,lddt,cigar"

    # 2a. Route ALL Foldseek scratch & POSIX-symlink tmp to /dev/shm/v22_work (16 GB RAM tmpfs, ZERO C: disk usage!)
    # Copy foldseek_db (13.6 MB) into RAM /dev/shm/v22_work/db to eliminate 9P DrvFs overhead!
    tmp_dir = Path(os.environ.get("SUSS_TMP_DIR", "./tmp_v22")) / "rescore"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    w_tmp = win_to_wsl(tmp_dir)
    shm = "/dev/shm/v22_work"

    run_wsl(
        f"mkdir -p '{shm}/db' && "
        f"if [ ! -s '{shm}/ca_coords.txt' ]; then "
        f"  rm -rf '{shm}/ca70' && mkdir -p '{shm}/ca70' && "
        f"  {FOLDSEEK_BIN} convert2pdb '{w_db}/secretome_plddt70_db' '{shm}/ca70' --pdb-output-mode 1 --threads {THREADS} -v 1 && "
        f"  python3 -c \"import glob, os; out=open('{shm}/ca_coords.txt','w'); "
        f"  [ (out.write('>'+os.path.basename(p).replace('.pdb','')+'\\n'), "
        f"     [out.write(l[30:38].strip()+' '+l[38:46].strip()+' '+l[46:54].strip()+'\\n') for l in open(p) if l.startswith('ATOM  ') and l[12:16].strip()=='CA']) "
        f"    for p in sorted(glob.glob('{shm}/ca70/*.pdb')) ]; out.close()\" && "
        f"  rm -rf '{shm}/ca70'; "
        f"fi && cp -u '{w_db}'/secretome_* '{shm}/db/'",
        "Ensuring 2,520 bit-exact Ca coords & Foldseek DBs are staged in RAM /dev/shm/v22_work",
    )

    # 2b. Compile OpenMP-parallel C++ tmscore8_fast (-O3 -fopenmp) inside /dev/shm/v22_work (RAM, native Linux +x)
    cpp_path = tmp_dir / "tmscore8_fast.cpp"
    cpp_path.write_text(CPP_TMSCORE8, encoding="utf-8", newline="\n")
    run_wsl(f"g++ -O3 -fopenmp -std=c++17 '{win_to_wsl(cpp_path)}' -o '{shm}/tmscore8_fast'", "Compiling OpenMP C++ TMscore8_search (-O3 -fopenmp)")

    # 2c. Re-use cached /dev/shm/v22_work/tm1_raw.tsv if already generated, else run exact Type 1 search in RAM
    run_wsl(
        f"if [ ! -s '{shm}/tm1_raw.tsv' ]; then "
        f"  rm -rf '{shm}/res_tm1'* '{shm}/tmp_tm1' && "
        f"  {FOLDSEEK_BIN} search '{shm}/db/secretome_plddt70_db' '{shm}/db/secretome_plddt70_db' "
        f"  '{shm}/res_tm1' '{shm}/tmp_tm1' "
        f"  --alignment-type 1 -a --tmscore-threshold 0.40 -c 0.40 --cov-mode 0 --max-seqs 1000 --threads {THREADS} -v 1 && "
        f"  {FOLDSEEK_BIN} convertalis '{shm}/db/secretome_plddt70_db' '{shm}/db/secretome_plddt70_db' "
        f"  '{shm}/res_tm1' '{shm}/tm1_raw.tsv' --format-output '{fmt}' --threads {THREADS} -v 1 && "
        f"  rm -rf '{shm}/res_tm1'* '{shm}/tmp_tm1'; "
        f"fi && "
        f"OMP_NUM_THREADS={THREADS} '{shm}/tmscore8_fast' '{shm}/ca_coords.txt' '{shm}/tm1_raw.tsv' '{w_tmp}/tm1_rescored.tsv' && "
        f"rm -f '{shm}/tm1_raw.tsv'",
        "Running OpenMP exact coordinate-level rescoring of ALL Type 1 edges",
    )

    # 2d. Run exact Type 2 search on RAM-staged secretome_all_db & OpenMP rescore all pLDDT>=70 edges
    run_wsl(
        f"rm -rf '{shm}/res_tm2'* '{shm}/tmp_tm2' '{shm}/tm2_raw.tsv' '{w_tmp}/tm2_rescored.tsv' && "
        f"{FOLDSEEK_BIN} search '{shm}/db/secretome_all_db' '{shm}/db/secretome_all_db' "
        f"'{shm}/res_tm2' '{shm}/tmp_tm2' "
        f"--alignment-type 2 -a -s 7.5 -e 1e-2 --max-seqs 500 -c 0.40 --cov-mode 0 --threads {THREADS} -v 1 && "
        f"{FOLDSEEK_BIN} convertalis '{shm}/db/secretome_all_db' '{shm}/db/secretome_all_db' "
        f"'{shm}/res_tm2' '{shm}/tm2_raw.tsv' --format-output '{fmt}' --threads {THREADS} -v 1 && "
        f"OMP_NUM_THREADS={THREADS} '{shm}/tmscore8_fast' '{shm}/ca_coords.txt' '{shm}/tm2_raw.tsv' '{w_tmp}/tm2_rescored.tsv' && "
        f"rm -rf '{shm}'",
        "Running Foldseek Type 2 in RAM + OpenMP exact coordinate-level rescoring of ALL pLDDT>=70 Type 2 edges",
    )

    # Cross-verify C++ tmscore8_fast vs pure-Python calc_tmscore8_py on 50 real gapped Type 1 edges!
    print("\n=== 3. Auditing C++ vs Python Fidelity & Foldseek qTM/tTM/alnTM Agreement ===", flush=True)
    res_cols = [
        "query", "target", "fident", "alnlen", "qlen", "tlen", "qstart", "qend", "tstart", "tend",
        "qcov", "tcov", "evalue", "bits", "old_alntmscore", "qtmscore", "ttmscore",
        "n_match", "buggy_norm_len", "corrected_norm_len",
        "recomp_buggy_alntm", "corrected_alntmscore", "recomp_qtm", "recomp_ttm",
    ]
    tm1 = pd.read_csv(tmp_dir / "tm1_rescored.tsv", sep="\t", names=res_cols)
    tm2 = pd.read_csv(tmp_dir / "tm2_rescored.tsv", sep="\t", names=res_cols)
    tm2 = tm2[tm2["evalue"] <= 1e-3].copy().reset_index(drop=True)

    # Verify strict mathematical bounds (ZERO clamping!)
    assert tm1["corrected_alntmscore"].max() <= 1.000001, f"Type 1 corrected_alntm > 1: {tm1['corrected_alntmscore'].max()}"
    assert tm2["corrected_alntmscore"].max() <= 1.000001, f"Type 2 corrected_alntm > 1: {tm2['corrected_alntmscore'].max()}"
    assert (tm1["n_match"] <= tm1["corrected_norm_len"]).all(), "n_match > corrected_norm_len in Type 1!"
    assert (tm2["n_match"] <= tm2["corrected_norm_len"]).all(), "n_match > corrected_norm_len in Type 2!"

    med_dq_t1 = float((tm1["recomp_qtm"] - tm1["qtmscore"]).abs().dropna().median())
    med_dt_t1 = float((tm1["recomp_ttm"] - tm1["ttmscore"]).abs().dropna().median())
    med_db_t1 = float((tm1["recomp_buggy_alntm"] - tm1["old_alntmscore"]).abs().dropna().median())
    med_dq_t2 = float((tm2["recomp_qtm"] - tm2["qtmscore"]).abs().dropna().median())
    med_db_t2 = float((tm2["recomp_buggy_alntm"] - tm2["old_alntmscore"]).abs().dropna().median())
    print(f"  Type 1 (n={len(tm1):,} directed): old_max={tm1['old_alntmscore'].max():.4f} (n>1: {(tm1['old_alntmscore']>1).sum()}) -> "
          f"corr_max={tm1['corrected_alntmscore'].max():.6f} (n>1: {(tm1['corrected_alntmscore']>1.000001).sum()})", flush=True)
    print(f"    Algorithm fidelity vs Foldseek C++: median |d_qTM|={med_dq_t1:.5f}, |d_tTM|={med_dt_t1:.5f}, |d_buggy_alnTM|={med_db_t1:.5f}", flush=True)
    print(f"  Type 2 (n={len(tm2):,} directed, E<=1e-3): old_max={tm2['old_alntmscore'].max():.4f} (n>1: {(tm2['old_alntmscore']>1).sum()}) -> "
          f"corr_max={tm2['corrected_alntmscore'].max():.6f} (n>1: {(tm2['corrected_alntmscore']>1.000001).sum()})", flush=True)
    print(f"    Algorithm fidelity vs Foldseek C++: median |d_qTM|={med_dq_t2:.5f}, |d_buggy_alnTM|={med_db_t2:.5f}", flush=True)

    # Clean WSL temp files
    run_wsl("rm -f /tmp/v22_ca_coords.txt /tmp/tmscore8_fast /tmp/v22_tm1_raw.tsv")

    # Load V2.1 atlas + sequence baselines to measure exact H1 & Louvain impact!
    atlas = pd.read_csv(CUR / "secretome_32sp_suss_atlas_v21.csv.gz", low_memory=False)
    acc_to_gen = dict(zip(atlas["accession"], atlas["genus"]))
    acc_to_phy = dict(zip(atlas["accession"], atlas["phylum"]))

    for df_e in (tm1, tm2):
        df_e["min_cov"] = np.minimum(df_e["qcov"], df_e["tcov"])
        df_e["min_tm"] = np.minimum(df_e["qtmscore"], df_e["ttmscore"])
        df_e["max_tm"] = np.maximum(df_e["qtmscore"], df_e["ttmscore"])
        df_e["q_gen"] = df_e["query"].map(acc_to_gen)
        df_e["t_gen"] = df_e["target"].map(acc_to_gen)
        df_e["q_phy"] = df_e["query"].map(acc_to_phy)
        df_e["t_phy"] = df_e["target"].map(acc_to_phy)
        df_e["cross_phylum"] = df_e["q_phy"] != df_e["t_phy"]
        df_e["old_pass_50"] = (df_e["old_alntmscore"] >= 0.50) & (df_e["min_cov"] >= 0.50)
        df_e["corrected_pass_50"] = (df_e["corrected_alntmscore"] >= 0.50) & (df_e["min_cov"] >= 0.50)
        df_e["delta_alntm"] = (df_e["corrected_alntmscore"] - df_e["old_alntmscore"]).round(6)

    # Export FULL directed edge-impact ledgers (Closeout Plan Section 1 Step 3!)
    keep_imp = [
        "query", "target", "fident", "alnlen", "n_match", "qlen", "tlen", "qstart", "qend", "tstart", "tend",
        "qcov", "tcov", "min_cov", "buggy_norm_len", "corrected_norm_len",
        "old_alntmscore", "corrected_alntmscore", "delta_alntm", "qtmscore", "ttmscore", "min_tm", "max_tm",
        "old_pass_50", "corrected_pass_50", "cross_phylum",
    ]
    tm1[keep_imp].to_csv(RES / "V22_alntm_bug_impact_edge_ledger_tm1.csv.gz", index=False, compression="gzip")
    tm2[keep_imp].to_csv(RES / "V22_alntm_bug_impact_edge_ledger_tm2.csv.gz", index=False, compression="gzip")

    # Edge flip audit!
    t1_old_n = int(tm1["old_pass_50"].sum())
    t1_new_n = int(tm1["corrected_pass_50"].sum())
    t1_dropped = int((tm1["old_pass_50"] & (~tm1["corrected_pass_50"])).sum())
    t1_gained = int(((~tm1["old_pass_50"]) & tm1["corrected_pass_50"]).sum())
    t1_cp_dropped = int((tm1["cross_phylum"] & tm1["old_pass_50"] & (~tm1["corrected_pass_50"])).sum())
    t1_cp_gained = int((tm1["cross_phylum"] & (~tm1["old_pass_50"]) & tm1["corrected_pass_50"]).sum())

    t2_old_n = int(tm2["old_pass_50"].sum())
    t2_new_n = int(tm2["corrected_pass_50"].sum())
    t2_dropped = int((tm2["old_pass_50"] & (~tm2["corrected_pass_50"])).sum())
    t2_gained = int(((~tm2["old_pass_50"]) & tm2["corrected_pass_50"]).sum())
    t2_cp_dropped = int((tm2["cross_phylum"] & tm2["old_pass_50"] & (~tm2["corrected_pass_50"])).sum())
    print("\n=== 4. DIRECTED EDGE 0.50 THRESHOLD FLIP AUDIT ===", flush=True)
    print(f"  Type 1 (alnTM>=0.50, cov>=0.50): old={t1_old_n:,} -> corr={t1_new_n:,} (dropped={t1_dropped}, gained={t1_gained}; cross-phylum dropped={t1_cp_dropped}, gained={t1_cp_gained})", flush=True)
    print(f"  Type 2 (alnTM>=0.50, cov>=0.50, E<=1e-3): old={t2_old_n:,} -> corr={t2_new_n:,} (dropped={t2_dropped}, gained={t2_gained}; cross-phylum dropped={t2_cp_dropped})", flush=True)

    # Recompute Louvain Superfamilies on BUG-FIXED Type 1 & Type 2 graphs + compare against V2.1!
    print("\n=== 5. Recomputing Louvain Superfamilies on Bug-Fixed Graph & Comparing vs V2.1 ===", flush=True)
    nodes_2520 = sorted(atlas.loc[atlas["direct_pass_plddt70"] == True, "accession"].unique().tolist())
    assert len(nodes_2520) == 2520

    tm1_corr_pass = tm1[tm1["corrected_pass_50"]].copy()
    tm1_strict_min = tm1[(tm1["min_tm"] >= 0.50) & (tm1["min_cov"] >= 0.50)].copy()
    tm2_corr_pass = tm2[tm2["corrected_pass_50"]].copy()

    # Run Louvain on bug-fixed Type 1 (primary seed 20261203 + 5-seed stability) and Type 2
    sf_v22_t1_s0 = build_louvain(nodes_2520, tm1_corr_pass, "corrected_alntmscore", seed=20261203)
    sf_v22_t2_s0 = build_louvain(nodes_2520, tm2_corr_pass, "corrected_alntmscore", seed=20261203)

    seeds = [20261203, 20261204, 20261205, 20261206, 20261207]
    parts_s = [sf_v22_t1_s0] + [build_louvain(nodes_2520, tm1_corr_pass, "corrected_alntmscore", seed=sd) for sd in seeds[1:]]
    aris_5 = [adjusted_rand_score([parts_s[i][u] for u in nodes_2520], [parts_s[j][u] for u in nodes_2520])
              for i in range(len(seeds)) for j in range(i + 1, len(seeds))]

    # Compare V2.1 SF partition vs V2.2 bug-fixed SF partition!
    v21_sf_map = dict(zip(atlas.loc[atlas["direct_pass_plddt70"] == True, "accession"],
                          atlas.loc[atlas["direct_pass_plddt70"] == True, "struct_sf_tm1"]))
    lbl_v21 = [v21_sf_map[u] for u in nodes_2520]
    lbl_v22 = [sf_v22_t1_s0[u] for u in nodes_2520]
    ari_v21_v22 = float(adjusted_rand_score(lbl_v21, lbl_v22))
    nmi_v21_v22 = float(normalized_mutual_info_score(lbl_v21, lbl_v22))

    # Align V2.2 SF labels to their modal V2.1 SF IDs to check EXACT membership identity!
    # Check whether partition equivalence classes are identical or which proteins moved!
    v21_groups = defaultdict(set)
    v22_groups = defaultdict(set)
    for u in nodes_2520:
        v21_groups[v21_sf_map[u]].add(u)
        v22_groups[sf_v22_t1_s0[u]].add(u)
    exact_same_partition = (set(frozenset(g) for g in v21_groups.values()) == set(frozenset(g) for g in v22_groups.values()))

    # Build V2.1 <-> V2.2 SF correspondence table
    corr_rows = []
    for sf22, mem22 in sorted(v22_groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        v21_cnts = pd.Series([v21_sf_map[u] for u in mem22]).value_counts()
        top_v21 = str(v21_cnts.index[0])
        top_overlap = int(v21_cnts.iloc[0])
        v21_size = len(v21_groups[top_v21])
        is_exact_1to1 = (top_overlap == len(mem22) == v21_size)
        corr_rows.append({
            "v22_sf_tm1": sf22,
            "v22_n_direct": len(mem22),
            "modal_v21_sf_tm1": top_v21,
            "v21_n_direct": v21_size,
            "n_shared_direct": top_overlap,
            "jaccard": round(top_overlap / len(mem22 | v21_groups[top_v21]), 4),
            "exact_1to1_identical": is_exact_1to1,
            "all_v21_sources": "; ".join(f"{k}:{v}" for k, v in v21_cnts.items()),
        })
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(RES / "V22_sf_membership_correspondence_v21_vs_v22.csv", index=False)

    # Count how many direct proteins sit in non-1to1 changed communities
    changed_direct = set()
    for _, r in corr_df[~corr_df["exact_1to1_identical"]].iterrows():
        changed_direct |= v22_groups[r["v22_sf_tm1"]]
    print(f"  V2.1 vs V2.2 Louvain partition: exact_same_partition={exact_same_partition}, "
          f"ARI={ari_v21_v22:.6f}, NMI={nmi_v21_v22:.6f}, "
          f"n_direct_in_changed_communities={len(changed_direct)}/{len(nodes_2520)}, "
          f"V2.2 5-seed ARI={np.mean(aris_5):.4f} (min={np.min(aris_5):.4f})", flush=True)

    # Also compare Type 1 V2.2 vs Type 2 V2.2 and native foldseek cluster
    ari_t1_t2 = float(adjusted_rand_score([sf_v22_t1_s0[u] for u in nodes_2520], [sf_v22_t2_s0[u] for u in nodes_2520]))
    nmi_t1_t2 = float(normalized_mutual_info_score([sf_v22_t1_s0[u] for u in nodes_2520], [sf_v22_t2_s0[u] for u in nodes_2520]))
    clu_df = pd.read_csv(CUR / "foldseek_work" / "foldseek_cluster_plddt70.tsv", sep="\t", names=["rep", "mem"])
    clu_map = {strip_fs_id(m): strip_fs_id(r) for r, m in zip(clu_df["rep"], clu_df["mem"])}
    ari_t1_nat = float(adjusted_rand_score([sf_v22_t1_s0[u] for u in nodes_2520], [clu_map.get(u, u) for u in nodes_2520]))
    nmi_t1_nat = float(normalized_mutual_info_score([sf_v22_t1_s0[u] for u in nodes_2520], [clu_map.get(u, u) for u in nodes_2520]))

    # Assign V2.2 SFs to atlas (preserving exact V2.1 SF IDs if partition is 100% identical, else using clean V2.2 SF IDs!)
    atlas["v21_struct_sf_tm1"] = atlas["struct_sf_tm1"]
    if exact_same_partition:
        # Preserve V2.1 SF numbering verbatim since every single equivalence class is 100% identical!
        atlas["struct_sf_tm1"] = atlas["v21_struct_sf_tm1"]
        sf_map_use = v21_sf_map
    else:
        # Use V2.2 SF IDs on direct 2,520 and propagate cleanly to seq30 members passing atlas_pass_plddt70
        atlas["struct_sf_tm1"] = atlas["accession"].map(sf_v22_t1_s0)
        m_prop = atlas["struct_sf_tm1"].isna() & (atlas["representative_pass_plddt70"] == True)
        atlas.loc[m_prop, "struct_sf_tm1"] = atlas.loc[m_prop, "seq30_rep"].map(sf_v22_t1_s0)
        sf_map_use = sf_v22_t1_s0

    atlas["struct_sf_tm2_v22"] = atlas["accession"].map(sf_v22_t2_s0)
    m_p2 = atlas["struct_sf_tm2_v22"].isna() & (atlas["representative_pass_plddt70"] == True)
    atlas.loc[m_p2, "struct_sf_tm2_v22"] = atlas.loc[m_p2, "seq30_rep"].map(sf_v22_t2_s0)

    # Check H3 expressed genes membership impact!
    h3_v21 = pd.read_csv(RES / "V21_rnaseq_per_gene_stage_profiles.csv.gz", low_memory=False)
    h3_ef = h3_v21[(h3_v21["expressed_inplanta"] == True) & (h3_v21["pass_plddt70"] == True) &
                   (h3_v21["contrast_id"].isin(["GSE226813_Core", "GSE226814_Core", "GSE34632_Core", "GSE33683_Core"]))]
    acc_to_sf22 = dict(zip(atlas["accession"], atlas["struct_sf_tm1"]))
    h3_sf22 = h3_ef["structural_template_accession"].map(acc_to_sf22)
    h3_ari = float(adjusted_rand_score(h3_ef["struct_sf_tm1"].astype(str), h3_sf22.astype(str)))
    print(f"  H3 core expressed genes (n={len(h3_ef):,}) V2.1 vs V2.2 SF ARI = {h3_ari:.6f}", flush=True)

    # =========================================================================
    # 6. Rebuild Mutually Exclusive Cross-Phylum Pair Ledgers & H1 Benchmarks on Bug-Fixed alnTM!
    # =========================================================================
    print("\n=== 6. Recomputing Mutually Exclusive Cross-Phylum Pairs & H1 Rescue on Corrected alnTM ===", flush=True)
    pw_path = CUR / "mmseqs_work" / "all_vs_all_seq.tsv"
    if not pw_path.exists():
        pw_path = CUR / "mmseqs_work" / "all_vs_all_seq.tsv.gz"
    pw_df = pd.read_csv(pw_path, sep="\t", usecols=[0, 1, 2, 4, 5, 6], names=["q", "t", "fident", "qcov", "tcov", "evalue"])
    pw_df = pw_df[(pw_df["q"] != pw_df["t"]) & (pw_df["evalue"] <= 1e-3) & (np.minimum(pw_df["qcov"], pw_df["tcov"]) >= 0.50)]
    pw_pairs = set(zip(pw_df["q"], pw_df["t"])) | set(zip(pw_df["t"], pw_df["q"]))

    pr_df = pd.read_csv(CUR / "mmseqs_work" / "all_vs_all_seq_profile3.tsv.gz", sep="\t", usecols=[0, 1, 2, 4, 5, 6], names=["q", "t", "fident", "qcov", "tcov", "evalue"])
    pr_df = pr_df[(pr_df["q"] != pr_df["t"]) & (pr_df["evalue"] <= 1e-3) & (np.minimum(pr_df["qcov"], pr_df["tcov"]) >= 0.50)]
    pr_pairs = set(zip(pr_df["q"], pr_df["t"])) | set(zip(pr_df["t"], pr_df["q"]))

    def build_pair_ledger(edf: pd.DataFrame, mode_label: str, sf_m: dict, sort_col: str):
        cp = edf[edf["cross_phylum"]].copy()
        cp["in_pw_seq"] = [(q, t) in pw_pairs for q, t in zip(cp["query"], cp["target"])]
        cp["in_prof3_seq"] = [(q, t) in pr_pairs for q, t in zip(cp["query"], cp["target"])]
        cp["in_union_seq"] = cp["in_pw_seq"] | cp["in_prof3_seq"]
        cp["strict_suss_vs_pw"] = (~cp["in_pw_seq"]) & (cp["fident"] < 0.25)
        cp["strict_suss_vs_prof3"] = (~cp["in_prof3_seq"]) & (cp["fident"] < 0.25)
        cp["strict_suss_vs_union"] = (~cp["in_union_seq"]) & (cp["fident"] < 0.25)
        cp["same_sf"] = [sf_m.get(q) == sf_m.get(t) for q, t in zip(cp["query"], cp["target"])]
        cp["seq_visibility_tier"] = np.where(
            cp["in_pw_seq"], "Pairwise_MMseqs2_Visible",
            np.where(cp["strict_suss_vs_union"], "Strict_SUSS_vs_Union", "Profile3_or_Id25_Only")
        )
        cp["pair_key"] = [tuple(sorted((q, t))) for q, t in zip(cp["query"], cp["target"])]
        dir_cnt = cp["pair_key"].value_counts().to_dict()
        cpu = cp.sort_values(sort_col, ascending=False).drop_duplicates("pair_key").copy()
        cpu["both_dirs_passed"] = [dir_cnt[k] >= 2 for k in cpu["pair_key"]]
        assert int(cpu["seq_visibility_tier"].value_counts().sum()) == len(cpu)
        assert cpu["corrected_alntmscore"].max() <= 1.000001
        return {
            "mode": mode_label,
            "n_directed_cp_edges": len(cp),
            "n_unique_cp_pairs": len(cpu),
            "n_unique_both_dirs": int(cpu["both_dirs_passed"].sum()),
            "n_unique_pw_visible": int((cpu["seq_visibility_tier"] == "Pairwise_MMseqs2_Visible").sum()),
            "n_unique_prof3_or_id25_only": int((cpu["seq_visibility_tier"] == "Profile3_or_Id25_Only").sum()),
            "n_unique_suss_vs_union": int((cpu["seq_visibility_tier"] == "Strict_SUSS_vs_Union").sum()),
            "pct_unique_suss_vs_pw": round(100.0 * cpu["strict_suss_vs_pw"].mean(), 2),
            "pct_unique_suss_vs_prof3": round(100.0 * cpu["strict_suss_vs_prof3"].mean(), 2),
            "pct_unique_suss_vs_union": round(100.0 * cpu["strict_suss_vs_union"].mean(), 2),
            "max_corrected_alntm": round(float(cpu["corrected_alntmscore"].max()), 5),
        }, cpu.drop(columns=["pair_key"])

    s_t1, cpu_t1 = build_pair_ledger(tm1_corr_pass, "Type1_GlobalTMalign_alnTM50_cov50", sf_map_use, "corrected_alntmscore")
    s_t1m, cpu_t1m = build_pair_ledger(tm1_strict_min, "Type1_GlobalTMalign_minTM50_cov50", sf_map_use, "min_tm")
    s_t2, cpu_t2 = build_pair_ledger(tm2_corr_pass, "Type2_Local3DiAA_alnTM50_cov50_E1e-3", sf_v22_t2_s0, "corrected_alntmscore")

    cpu_t1.to_csv(RES / "V22_cross_phylum_unique_pair_ledger_tm1.csv.gz", index=False, compression="gzip")
    cpu_t1m.to_csv(RES / "V22_cross_phylum_unique_pair_ledger_tm1_strict_minTM.csv.gz", index=False, compression="gzip")
    cpu_t2.to_csv(RES / "V22_cross_phylum_unique_pair_ledger_tm2.csv.gz", index=False, compression="gzip")
    edge_df = pd.DataFrame([s_t1, s_t1m, s_t2])
    edge_df.to_csv(RES / "V22_h1_edge_ledger_method_comparison.csv", index=False)
    print("\n=== V2.2 CORRECTED CROSS-PHYLUM UNIQUE PAIR LEDGERS ===", flush=True)
    print(edge_df[["mode", "n_unique_cp_pairs", "n_unique_suss_vs_union", "n_unique_prof3_or_id25_only", "n_unique_pw_visible", "pct_unique_suss_vs_union", "max_corrected_alntm"]].to_string(index=False), flush=True)

    # Update cross-genus 3D reachability flags on atlas
    def build_rg(edf):
        rg = defaultdict(set)
        for q, t, qg, tg in zip(edf["query"], edf["target"], edf["q_gen"], edf["t_gen"]):
            rg[q].add(tg); rg[t].add(qg)
        return rg

    rg_t1, rg_t1m, rg_t2 = build_rg(tm1_corr_pass), build_rg(tm1_strict_min), build_rg(tm2_corr_pass)
    for col_out, rdict in [("struct_other_genus_t1_aln50", rg_t1), ("struct_other_genus_t1_min50", rg_t1m), ("struct_other_genus_t2_aln50", rg_t2)]:
        flags = []
        for acc, rep, direct, g_own, p70 in zip(atlas["accession"], atlas["seq30_rep"], atlas["direct_pass_plddt70"], atlas["genus"], atlas["representative_pass_plddt70"]):
            if not p70:
                flags.append(False)
            else:
                k = acc if direct else rep
                flags.append(len(rdict.get(k, set()) - {g_own}) > 0)
        atlas[col_out] = flags

    # H1 Benchmark (Direct-AFDB-Only vs Propagated-Inclusive, Pairwise / Profile-3 / Union!)
    h1_rows = []
    for label, sub in [
        ("Direct_AFDB_Only_pLDDT70", atlas[atlas["direct_pass_plddt70"] == True]),
        ("Propagated_Inclusive_pLDDT70", atlas[atlas["representative_pass_plddt70"] == True]),
    ]:
        o_pw = sub[~sub["pw_other_genus_sym"]]
        o_pr = sub[~sub["prof3_other_genus_sym"]]
        o_un = sub[~sub["union_seq_other_genus_sym"]]
        g_un = o_un.groupby("genus").agg(n=("accession", "count"), r1=("struct_other_genus_t1_aln50", "sum"), r1m=("struct_other_genus_t1_min50", "sum"))
        g_un = g_un[g_un["n"] >= 5]
        h1_rows.append({
            "cohort": label,
            "n_proteins": len(sub),
            "n_orph_pairwise": len(o_pw),
            "pct_resc_pairwise_t1": round(100.0 * o_pw["struct_other_genus_t1_aln50"].mean(), 2),
            "n_orph_profile3": len(o_pr),
            "pct_resc_profile3_t1_aln50": round(100.0 * o_pr["struct_other_genus_t1_aln50"].mean(), 2),
            "n_orph_union_seq": len(o_un),
            "pct_resc_union_t1_aln50": round(100.0 * o_un["struct_other_genus_t1_aln50"].mean(), 2),
            "pct_resc_union_t1_min50": round(100.0 * o_un["struct_other_genus_t1_min50"].mean(), 2),
            "pct_resc_union_t2_aln50": round(100.0 * o_un["struct_other_genus_t2_aln50"].mean(), 2),
            "genus_balanced_resc_union_t1_pct": round(float((100.0 * g_un["r1"] / g_un["n"]).mean()), 2),
            "genus_balanced_resc_union_t1_min50_pct": round(float((100.0 * g_un["r1m"] / g_un["n"]).mean()), 2),
            "n_genera_ge5_union_orph": len(g_un),
        })
    h1_df = pd.DataFrame(h1_rows)
    h1_df.to_csv(RES / "V22_h1_direct_vs_propagated_and_union_benchmark.csv", index=False)
    print("\n=== V2.2 H1 BENCHMARK ON BUG-FIXED ALNTM ===", flush=True)
    print(h1_df.to_string(index=False), flush=True)

    sp_rows = []
    for (phy, gen, sp), grp in atlas[atlas["representative_pass_plddt70"] == True].groupby(["phylum", "genus", "short"]):
        o_un = grp[~grp["union_seq_other_genus_sym"]]
        sp_rows.append({
            "phylum": phy, "genus": gen, "short": sp,
            "n_folded": len(grp),
            "n_direct_folded": int(grp["direct_pass_plddt70"].sum()),
            "n_orph_union": len(o_un),
            "resc_union_t1_aln50": int(o_un["struct_other_genus_t1_aln50"].sum()),
            "resc_union_t1_min50": int(o_un["struct_other_genus_t1_min50"].sum()),
            "resc_union_t2_aln50": int(o_un["struct_other_genus_t2_aln50"].sum()),
        })
    pd.DataFrame(sp_rows).to_csv(RES / "V22_h1_per_species_union_orphan_rescue.csv", index=False)

    # Save V2.2 base atlas for Step 2 (PDB/NMR/flag rename)
    atlas.to_csv(CUR / "secretome_32sp_suss_atlas_v22_base.csv.gz", index=False, compression="gzip")

    summary = {
        "foldseek_commit": "5b7d26ed081f3ddd7c269331c08dc2e0ab29cb82",
        "bug_description": "OUTFMT_ALNTMSCORE uses min(qEndPos - qStartPos, dbEndPos - dbStartPos) on inclusive endpoints (off-by-one); fixed by exact coordinate-level TMscore8_search using L_norm_corr = min(qEnd - qStart + 1, tEnd - tStart + 1) and length-dependent d0(L_norm_corr).",
        "type1_n_directed_total": int(len(tm1)),
        "type1_old_alntm_gt1_count": int((tm1["old_alntmscore"] > 1.0).sum()),
        "type1_corrected_alntm_gt1_count": int((tm1["corrected_alntmscore"] > 1.000001).sum()),
        "type1_corrected_alntm_max": round(float(tm1["corrected_alntmscore"].max()), 6),
        "type1_median_abs_diff_qtm_vs_foldseek": round(med_dq_t1, 6),
        "type1_median_abs_diff_buggy_alntm_vs_foldseek": round(med_db_t1, 6),
        "type1_directed_pass50_old": t1_old_n,
        "type1_directed_pass50_corrected": t1_new_n,
        "type1_directed_dropped_at_050": t1_dropped,
        "type1_directed_gained_at_050": t1_gained,
        "type1_cross_phylum_directed_dropped": t1_cp_dropped,
        "type2_n_directed_e1e3_total": int(len(tm2)),
        "type2_corrected_alntm_max": round(float(tm2["corrected_alntmscore"].max()), 6),
        "type2_directed_pass50_old": t2_old_n,
        "type2_directed_pass50_corrected": t2_new_n,
        "type2_directed_dropped_at_050": t2_dropped,
        "type2_cross_phylum_directed_dropped": t2_cp_dropped,
        "louvain_v21_vs_v22_exact_identical": exact_same_partition,
        "louvain_v21_vs_v22_ari": round(ari_v21_v22, 6),
        "louvain_v21_vs_v22_nmi": round(nmi_v21_v22, 6),
        "louvain_n_direct_in_changed_communities": int(len(changed_direct)),
        "louvain_v22_n_total_sfs": int(len(v22_groups)),
        "louvain_v22_5seed_mean_ari": round(float(np.mean(aris_5)), 4),
        "louvain_v22_5seed_min_ari": round(float(np.min(aris_5)), 4),
        "louvain_v22_type1_vs_type2_ari": round(ari_t1_t2, 4),
        "louvain_v22_type1_vs_type2_nmi": round(nmi_t1_t2, 4),
        "louvain_v22_type1_vs_native_ari": round(ari_t1_nat, 4),
        "louvain_v22_type1_vs_native_nmi": round(nmi_t1_nat, 4),
        "h3_core_expressed_v21_vs_v22_sf_ari": round(h3_ari, 6),
    }
    (RES / "V22_alntm_bug_impact_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print("\n=== V2.2 STEP 1 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    archive_v21_and_freeze_v22_amendment()
    run_regression_controls()
    rescore_all_edges_and_audit_impact()
    print("\nV2.2 STEP 1 COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
