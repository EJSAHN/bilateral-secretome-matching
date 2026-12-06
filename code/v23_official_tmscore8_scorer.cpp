/*
 * V2.3 Production Fixed-Alignment Official TMscore8_search Batch Scorer
 *
 * Calls the unmodified upstream Zhang & Skolnick (2005) TMalign.cpp (20220412)
 * functions `parameter_set4final` and `TMscore8_search` with `simplify_step = 1`,
 * full 20-iteration refinement, and exact residue selection / convergence criteria.
 *
 * Upstream source included verbatim from `third_party/TMalign.cpp`
 * (SHA-256: c68bb4ddc4f6162b2aa53fafb53ed8007eb3f24c21e62ced18a93604742fb013).
 *
 * Computes all three exact normalization scores on 100% of candidate rows:
 *   - alntm_exact_inclusive : L_norm = min(qend - qstart + 1, tend - tstart + 1)
 *   - qtm_exact             : L_norm = qlen (no +1)
 *   - ttm_exact             : L_norm = tlen (no +1)
 *   - mintm_exact           : min(qtm_exact, ttm_exact)
 *   - maxtm_exact           : max(qtm_exact, ttm_exact)
 *
 * Enforces strict mathematical & geometric invariants on every row:
 *   - Coordinate length match (qlen == |Q|, tlen == |T|) & 1-based bounds
 *   - CIGAR consumed query span == qend - qstart + 1 and target span == tend - tstart + 1
 *   - 0 < n_match <= L_norm_inclusive
 *   - No NaN/Inf; 0.0 <= score <= 1.000001 for all exact scores (zero clamping)
 *
 * Compile:
 *   g++ -O3 -fopenmp -std=c++17 code/v23_official_tmscore8_scorer.cpp -o v23_scorer
 *
 * Usage:
 *   ./v23_scorer ca_coords.txt foldseek_21col.tsv output.tsv [--allow-self]
 */

#define main official_program_main
#include "third_party/TMalign.cpp"
#undef main

#include <algorithm>
#include <atomic>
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

struct CaVec3 {
    double x, y, z;
};

static double tmscore8_official(const std::vector<CaVec3>& Q,
                                const std::vector<CaVec3>& T,
                                int L_norm) {
    const int n = static_cast<int>(Q.size());
    if (n <= 0 || L_norm <= 0) return 0.0;
    double **r1 = nullptr, **r2 = nullptr, **x = nullptr, **y = nullptr, **xt = nullptr;
    NewArray(&r1, n, 3);
    NewArray(&r2, n, 3);
    NewArray(&x, n, 3);
    NewArray(&y, n, 3);
    NewArray(&xt, n, 3);
    for (int i = 0; i < n; ++i) {
        x[i][0] = T[i].x; x[i][1] = T[i].y; x[i][2] = T[i].z;
        y[i][0] = Q[i].x; y[i][1] = Q[i].y; y[i][2] = Q[i].z;
    }
    double min_d0 = 0.0, L = 0.0, d0 = 0.0, search_d0 = 0.0;
    double t[3] = {0.0, 0.0, 0.0};
    double u[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    double R = 0.0;
    parameter_set4final(static_cast<double>(L_norm), min_d0, L, d0, search_d0, 0);
    double score = TMscore8_search(
        r1, r2, x, y, xt, n, t, u,
        /*simplify_step=*/1,
        /*score_sum_method=*/0,
        &R,
        /*local_d0_search=*/search_d0,
        /*Lnorm=*/L,
        /*score_d8=*/9999.0,
        /*d0=*/d0
    );
    DeleteArray(&r1, n);
    DeleteArray(&r2, n);
    DeleteArray(&x, n);
    DeleteArray(&y, n);
    DeleteArray(&xt, n);
    return score;
}

static std::string strip_ext(const std::string& s) {
    for (const char* suf : {".pdb.gz", ".pdb", ".cif.gz", ".cif"}) {
        const size_t sl = std::strlen(suf);
        if (s.size() > sl && s.compare(s.size() - sl, sl, suf) == 0) {
            return s.substr(0, s.size() - sl);
        }
    }
    return s;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: v23_scorer ca_coords.txt input_21col.tsv output.tsv [--allow-self]\n";
        return 1;
    }
    bool allow_self = false;
    for (int a = 4; a < argc; ++a) {
        if (std::string(argv[a]) == "--allow-self") allow_self = true;
    }

    // 1. Load C-alpha coordinates
    std::unordered_map<std::string, std::vector<CaVec3>> coords;
    {
        std::ifstream fin(argv[1]);
        if (!fin) {
            std::cerr << "ERROR: cannot open coordinate file: " << argv[1] << "\n";
            return 2;
        }
        std::string line, cur;
        while (std::getline(fin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line[0] == '>') {
                cur = strip_ext(line.substr(1));
                coords[cur].reserve(256);
            } else {
                double x = 0, y = 0, z = 0;
                if (std::sscanf(line.c_str(), "%lf %lf %lf", &x, &y, &z) == 3) {
                    coords[cur].push_back({x, y, z});
                }
            }
        }
    }

    // 2. Load candidate alignments
    std::vector<std::string> lines;
    {
        std::ifstream in(argv[2]);
        if (!in) {
            std::cerr << "ERROR: cannot open input TSV: " << argv[2] << "\n";
            return 3;
        }
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) lines.push_back(std::move(line));
        }
    }

    const size_t N = lines.size();
    std::vector<std::string> out_lines(N);
    std::atomic<int> invariant_errors{0};
    std::atomic<int> missing_coord_rows{0};

    #pragma omp parallel for schedule(dynamic, 32)
    for (size_t idx = 0; idx < N; ++idx) {
        const std::string& line = lines[idx];
        // Input Foldseek 21 columns (0-based):
        // 0:query 1:target 2:fident 3:alnlen 4:qlen 5:tlen 6:qstart 7:qend 8:tstart 9:tend
        // 10:qcov 11:tcov 12:evalue 13:bits 14:legacy_alntm 15:legacy_qtm 16:legacy_ttm
        // 17:rmsd 18:prob 19:lddt 20:cigar
        std::vector<std::string> f;
        f.reserve(22);
        size_t pos = 0, nxt = 0;
        while ((nxt = line.find('\t', pos)) != std::string::npos) {
            f.push_back(line.substr(pos, nxt - pos));
            pos = nxt + 1;
        }
        f.push_back(line.substr(pos));
        if (f.size() < 21) {
            invariant_errors.fetch_add(1);
            continue;
        }
        const std::string qid = strip_ext(f[0]);
        const std::string tid = strip_ext(f[1]);
        if (!allow_self && qid == tid) continue;

        auto iq = coords.find(qid);
        auto it = coords.find(tid);
        if (iq == coords.end() || it == coords.end()) {
            missing_coord_rows.fetch_add(1);
            continue;
        }
        const auto& qc = iq->second;
        const auto& tc = it->second;

        const int qlen = std::stoi(f[4]);
        const int tlen = std::stoi(f[5]);
        const int qs = std::stoi(f[6]);
        const int qe = std::stoi(f[7]);
        const int ts = std::stoi(f[8]);
        const int te = std::stoi(f[9]);
        const std::string& cig = f[20];

        // Strict coordinate length & endpoint bounds invariant
        if (qlen != static_cast<int>(qc.size()) || tlen != static_cast<int>(tc.size()) ||
            qs < 1 || qs > qe || qe > qlen || ts < 1 || ts > te || te > tlen) {
            #pragma omp critical
            std::cerr << "INVARIANT ERROR (bounds) on " << qid << " -> " << tid
                      << " qlen=" << qlen << "/" << qc.size()
                      << " tlen=" << tlen << "/" << tc.size()
                      << " q=" << qs << ".." << qe << " t=" << ts << ".." << te << "\n";
            invariant_errors.fetch_add(1);
            continue;
        }

        // Parse CIGAR (M advances q & t; I advances q; D advances t) and check exact span consumption
        int qi = qs - 1;
        int ti = ts - 1;
        int q_consumed = 0;
        int t_consumed = 0;
        std::vector<CaVec3> qa;
        std::vector<CaVec3> ta;
        qa.reserve(std::min(qlen, tlen));
        ta.reserve(std::min(qlen, tlen));
        int num = 0;
        bool bad_cigar = false;
        for (char ch : cig) {
            if (ch >= '0' && ch <= '9') {
                num = num * 10 + (ch - '0');
            } else {
                const int cnt = (num == 0) ? 1 : num;
                if (ch == 'M') {
                    for (int k = 0; k < cnt; ++k) {
                        if (qi >= static_cast<int>(qc.size()) || ti >= static_cast<int>(tc.size())) {
                            bad_cigar = true;
                            break;
                        }
                        qa.push_back(qc[qi]);
                        ta.push_back(tc[ti]);
                        ++qi;
                        ++ti;
                    }
                    q_consumed += cnt;
                    t_consumed += cnt;
                } else if (ch == 'I') {
                    qi += cnt;
                    q_consumed += cnt;
                } else if (ch == 'D') {
                    ti += cnt;
                    t_consumed += cnt;
                } else {
                    bad_cigar = true;
                }
                num = 0;
                if (bad_cigar) break;
            }
        }

        const int q_span = qe - qs + 1;
        const int t_span = te - ts + 1;
        const int L_incl = std::min(q_span, t_span);
        const int n_match = static_cast<int>(qa.size());

        if (bad_cigar || q_consumed != q_span || t_consumed != t_span ||
            n_match <= 0 || n_match > L_incl) {
            #pragma omp critical
            std::cerr << "INVARIANT ERROR (CIGAR/span) on " << qid << " -> " << tid
                      << " q_cons=" << q_consumed << "/" << q_span
                      << " t_cons=" << t_consumed << "/" << t_span
                      << " n_match=" << n_match << " L_incl=" << L_incl << "\n";
            invariant_errors.fetch_add(1);
            continue;
        }

        // Official TMalign.cpp TMscore8_search across ALL THREE normalizations (100% of rows!)
        const double alntm_exact = tmscore8_official(qa, ta, L_incl);
        const double qtm_exact   = tmscore8_official(qa, ta, qlen);
        const double ttm_exact   = tmscore8_official(qa, ta, tlen);
        const double mintm_exact = std::min(qtm_exact, ttm_exact);
        const double maxtm_exact = std::max(qtm_exact, ttm_exact);

        if (!std::isfinite(alntm_exact) || !std::isfinite(qtm_exact) || !std::isfinite(ttm_exact) ||
            alntm_exact < 0.0 || alntm_exact > 1.000001 ||
            qtm_exact < 0.0 || qtm_exact > 1.000001 ||
            ttm_exact < 0.0 || ttm_exact > 1.000001) {
            #pragma omp critical
            std::cerr << "INVARIANT ERROR (score range) on " << qid << " -> " << tid
                      << " alntm=" << alntm_exact << " qtm=" << qtm_exact << " ttm=" << ttm_exact << "\n";
            invariant_errors.fetch_add(1);
            continue;
        }

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(6)
            << qid << '\t' << tid << '\t' << f[2] << '\t' << f[3] << '\t'
            << qlen << '\t' << tlen << '\t' << qs << '\t' << qe << '\t' << ts << '\t' << te << '\t'
            << f[10] << '\t' << f[11] << '\t' << f[12] << '\t' << f[13] << '\t'
            << f[14] << '\t' << f[15] << '\t' << f[16] << '\t'
            << n_match << '\t' << L_incl << '\t'
            << alntm_exact << '\t' << qtm_exact << '\t' << ttm_exact << '\t'
            << mintm_exact << '\t' << maxtm_exact << '\t' << cig << '\n';
        out_lines[idx] = oss.str();
    }

    if (invariant_errors.load() > 0) {
        std::cerr << "FATAL: " << invariant_errors.load() << " invariant violations encountered!\n";
        return 10;
    }

    std::ofstream out(argv[3]);
    if (!out) {
        std::cerr << "ERROR: cannot write output TSV: " << argv[3] << "\n";
        return 4;
    }
    for (const auto& s : out_lines) {
        if (!s.empty()) out << s;
    }
    std::cerr << "v23_scorer OK: input_lines=" << N
              << " missing_coord_skipped=" << missing_coord_rows.load()
              << " invariant_errors=0\n";
    return 0;
}
