// Kittiwake: iterative profile protein homology search.
// Query-indexed similar-k-mer seeding -> diagonal 2-hit/1-hit ungapped filter ->
// striped Smith-Waterman (AVX2, 16-bit) -> PSSM re-search iterations.
// Written from scratch for the benchmark; no third-party search code.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int8_t i8;
typedef int16_t i16;

static int NT = 8;
static const u8 XC = 20, SENT = 21;
static const int FULLDIAG = INT_MIN;

static double now() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}
static double T0;
static void logmsg(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#include <cstdarg>
static void logmsg(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  fprintf(stderr, "[%8.2fs] ", now() - T0);
  vfprintf(stderr, fmt, ap);
  fputc('\n', stderr);
  va_end(ap);
}
static void die(const char* m) {
  fprintf(stderr, "fatal: %s\n", m);
  exit(1);
}

template <class F>
static void parfor(size_t n, size_t chunk, F f) {
  std::atomic<size_t> next(0);
  auto worker = [&](int tid) {
    for (;;) {
      size_t a = next.fetch_add(chunk);
      if (a >= n) break;
      size_t b = std::min(n, a + chunk);
      f(tid, a, b);
    }
  };
  std::vector<std::thread> th;
  for (int t = 1; t < NT; t++) th.emplace_back(worker, t);
  worker(0);
  for (auto& x : th) x.join();
}

// large zero-initialised array backed by (transparent) huge pages when available
template <class T>
struct Big {
  T* p = nullptr;
  size_t n = 0, bytes = 0;
  void alloc(size_t n_) {
    release();
    n = n_;
    bytes = ((n * sizeof(T) + 4096) + ((size_t)2 << 20) - 1) & ~(((size_t)2 << 20) - 1);
    void* m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) die("out of memory (mmap)");
#ifdef MADV_HUGEPAGE
    madvise(m, bytes, MADV_HUGEPAGE);
#endif
    p = (T*)m;
  }
  void release() {
    if (p) munmap((void*)p, bytes);
    p = nullptr;
    n = bytes = 0;
  }
  T* data() { return p; }
  const T* data() const { return p; }
  size_t size() const { return n; }
  T& operator[](size_t i) { return p[i]; }
  const T& operator[](size_t i) const { return p[i]; }
  ~Big() { release(); }
};

// ---------------------------------------------------------------- matrix
static const char* AA = "ARNDCQEGHILKMFPSTWYV";
static const i8 B62[20][20] = {
    {4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0},
    {-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3},
    {-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3},
    {-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3},
    {0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1},
    {-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2},
    {-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2},
    {0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3},
    {-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3},
    {-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3},
    {-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1},
    {-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2},
    {-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1},
    {-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1},
    {-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2},
    {1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2},
    {0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0},
    {-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3},
    {-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1},
    {0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4}};
static const double BG[20] = {0.07805, 0.05129, 0.04487, 0.05364, 0.01925, 0.04264, 0.06295,
                              0.07377, 0.02199, 0.05142, 0.09019, 0.05744, 0.02243, 0.03856,
                              0.05203, 0.07120, 0.05841, 0.01330, 0.03216, 0.06441};
static const double LAMBDA_U = 0.3176;             // ungapped BLOSUM62
static const double LAMBDA_G = 0.267, K_G = 0.041; // gapped 11/1
static const int GAPO = 12, GAPE = 1;              // first gap residue costs 12, each further 1
static double RMAT[20][20];                        // exp(lambda*s_ab)
static double BGEXP[20];                           // expected score of residue vs background
static u8 ENC[256];
static i8 M32[32 * 32]; // residue x residue scores incl. X (-1) and separators (-100)

static void init_tables() {
  memset(ENC, 255, sizeof ENC);
  for (int c = 'A'; c <= 'Z'; c++) ENC[c] = ENC[c + 32] = XC;
  for (int i = 0; i < 20; i++) ENC[(u8)AA[i]] = ENC[(u8)(AA[i] + 32)] = i;
  ENC['B'] = ENC['b'] = 3;
  ENC['Z'] = ENC['z'] = 6;
  ENC['J'] = ENC['j'] = 10;
  ENC['U'] = ENC['u'] = 4;
  ENC['O'] = ENC['o'] = 11;
  for (int a = 0; a < 32; a++)
    for (int b = 0; b < 32; b++)
      M32[a * 32 + b] = (a < 20 && b < 20) ? B62[a][b] : ((a <= 20 && b <= 20) ? -1 : -100);
  for (int a = 0; a < 20; a++) {
    double e = 0;
    for (int b = 0; b < 20; b++) {
      if (B62[a][b] != B62[b][a]) die("matrix asymmetric");
      RMAT[a][b] = exp(LAMBDA_U * B62[a][b]);
      e += BG[b] * B62[a][b];
    }
    BGEXP[a] = e;
  }
}

// ---------------------------------------------------------------- sequences
struct SeqDB {
  u8* seq = nullptr; // residues; every sequence is bracketed by SENT bytes
  u64 cap = 0, used = 0, total = 0;
  std::vector<u64> off;
  std::vector<u32> len;
  std::vector<char> names;
  std::vector<u64> noff;
  size_t n() const { return len.size(); }
  const char* name(size_t i) const { return names.data() + noff[i]; }
};

static void load_fasta(const char* path, SeqDB& db) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) die("cannot open fasta");
  struct stat st;
  fstat(fd, &st);
  u64 fsz = st.st_size;
  db.cap = fsz + 8192;
  db.seq = (u8*)mmap(nullptr, db.cap, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (db.seq == MAP_FAILED) die("mmap failed");
#ifdef MADV_HUGEPAGE
  madvise(db.seq, db.cap, MADV_HUGEPAGE);
#endif
  memset(db.seq, SENT, 64);
  db.used = 64;
  size_t SEG = (size_t)std::min<u64>(fsz + 2, (u64)192 << 20);
  std::vector<char> buf(SEG + 1);
  size_t have = 0;
  bool eof = false;
  struct TL {
    std::vector<u8> s;
    std::vector<u32> lens;
    std::vector<char> nm;
  };
  std::vector<TL> tl(NT);
  while (!eof || have) {
    while (!eof && have < buf.size() - 1) {
      ssize_t r = read(fd, buf.data() + have, buf.size() - 1 - have);
      if (r <= 0) {
        eof = true;
        break;
      }
      have += r;
    }
    size_t p = have;
    if (!eof) {
      p = have - 1;
      while (p > 0 && !(buf[p] == '>' && buf[p - 1] == '\n')) p--;
      if (p == 0) {
        buf.resize(buf.size() * 2);
        continue;
      }
    }
    const char* B = buf.data();
    std::vector<size_t> bnd(NT + 1);
    for (int r = 0; r <= NT; r++) {
      size_t x = p * r / NT;
      if (r == NT) x = p;
      while (x < p && !(B[x] == '>' && (x == 0 || B[x - 1] == '\n'))) x++;
      bnd[r] = x;
    }
    bnd[0] = 0;
    parfor(NT, 1, [&](int, size_t ra, size_t) {
      TL& t = tl[ra];
      t.s.clear();
      t.lens.clear();
      t.nm.clear();
      size_t pos = bnd[ra], b = bnd[ra + 1];
      while (pos < b) {
        const char* eol = (const char*)memchr(B + pos, '\n', b - pos);
        size_t e = eol ? (size_t)(eol - B) : b;
        if (B[pos] != '>') {
          pos = e + 1;
          continue;
        }
        size_t ns = pos + 1, ne = ns;
        while (ne < e && !isspace((unsigned char)B[ne])) ne++;
        t.nm.insert(t.nm.end(), B + ns, B + ne);
        t.nm.push_back(0);
        pos = e + 1;
        size_t start = t.s.size();
        while (pos < b && B[pos] != '>') {
          eol = (const char*)memchr(B + pos, '\n', b - pos);
          e = eol ? (size_t)(eol - B) : b;
          size_t old = t.s.size();
          t.s.resize(old + (e - pos));
          u8* w = t.s.data() + old;
          for (size_t x = pos; x < e; x++) {
            u8 c = ENC[(u8)B[x]];
            *w = c;
            w += (c != 255);
          }
          t.s.resize(w - t.s.data());
          pos = e + 1;
        }
        t.lens.push_back((u32)(t.s.size() - start));
        t.s.push_back(SENT);
      }
    });
    for (int r = 0; r < NT; r++) {
      TL& t = tl[r];
      if (db.used + t.s.size() > db.cap) die("sequence buffer overflow");
      memcpy(db.seq + db.used, t.s.data(), t.s.size());
      u64 cur = db.used;
      for (u32 L : t.lens) {
        db.off.push_back(cur);
        db.len.push_back(L);
        db.total += L;
        cur += (u64)L + 1;
      }
      db.used += t.s.size();
      u64 nb = db.names.size();
      db.names.insert(db.names.end(), t.nm.begin(), t.nm.end());
      const char* np = t.nm.data();
      size_t o = 0;
      for (size_t i = 0; i < t.lens.size(); i++) {
        db.noff.push_back(nb + o);
        o += strlen(np + o) + 1;
      }
    }
    memmove(buf.data(), buf.data() + p, have - p);
    have -= p;
  }
  close(fd);
}

// ---------------------------------------------------------------- params
struct Params {
  int k = 6, T = 22, twohit = 1, W = 32, mind = 1, xdrop = 16, ungThr = 30;
  int nalign = 5000, iters = 2, maxhits = 4000, brute = 0, maxinc = 400, tbW = 24;
  double incE = 1e-3, repE = 10, beta = 10, maxEnt = 6e8, bias = 1.0;
  int lenadj = 0, revnull = 0, mask = 1, l1w = 16;
  double revw = 1.0, revmargin = 3.0, maxcells = 1.5e11, single = 1.0;
  double revmargin_inc = 3.0; // reverse-null margin applied for profile inclusion only
  int freezemask = 0;         // keep low-complexity query columns out of profile updates
  double tlimit = 5400; // seconds; no new iteration is started if it could end after this
  int tbdrop = 25, tbminseg = 25, tbtrim = 8, skipconv = 1;
  double epr = 0, epra = 0, eprb = 0; // index entries per query residue: last / first / middle iteration (0 = fixed T)
  int Ta = 0, Tb = 0; // k-mer thresholds for the first / middle iterations (0 = use T)
  double l1frac = 0.6;
};
static Params P;

// ---------------------------------------------------------------- queries
struct Query {
  int len = 0;
  u64 gstart = 0;
  const u8* seq = nullptr;
  i8* pssm = nullptr;      // len x 32, points into PSSM_G
  std::vector<u8> masked;  // low complexity flags
  std::vector<float> bias; // local composition bias correction
};
static std::vector<Query> QS;
static std::vector<u32> G2Q;
static std::vector<i8> PSSM_G; // (QTOT+2) x 32, separator rows are -100
static u64 QTOT = 0;
static std::vector<u8> ACTIVE; // 0 = profile converged, query is not searched again
static std::vector<u8> QCONS_V; // consensus residue per global query position (padded)
static u8* QCONS = nullptr;

static void query_static(Query& q) {
  int L = q.len;
  q.masked.assign(L, 0);
  q.bias.assign(L, 0.f);
  // SEG-like low-complexity mask: window 12, entropy <= 2.2 bits
  const int Wd = 12;
  if (P.mask && L >= Wd) {
    int cnt[32] = {0};
    for (int i = 0; i < L; i++) {
      cnt[q.seq[i]]++;
      if (i >= Wd) cnt[q.seq[i - Wd]]--;
      if (i >= Wd - 1) {
        double H = 0;
        for (int a = 0; a < 21; a++)
          if (cnt[a]) {
            double f = cnt[a] / (double)Wd;
            H -= f * log2(f);
          }
        if (H <= 2.2)
          for (int j = i - Wd + 1; j <= i; j++) q.masked[j] = 1;
      }
    }
  }
  // local composition bias (window +-20): bg expectation minus local mean score
  for (int i = 0; i < L; i++) {
    int a = q.seq[i];
    if (a >= 20) continue;
    int lo = std::max(0, i - 20), hi = std::min(L - 1, i + 20);
    double s = 0;
    int c = 0;
    for (int j = lo; j <= hi; j++) {
      if (j == i) continue;
      int b = q.seq[j];
      s += (b < 20) ? B62[a][b] : -1;
      c++;
    }
    if (c >= 10) q.bias[i] = (float)(P.bias * (BGEXP[a] - s / c));
  }
}

static inline i8 clampi8(double v) {
  int r = (int)lrint(v);
  return (i8)std::max(-20, std::min(20, r));
}

static void pssm_from_seq(Query& q) {
  int L = q.len;
  memset(q.pssm, (i8)-100, (size_t)L * 32);
  for (int i = 0; i < L; i++) {
    int a = q.seq[i];
    i8* row = &q.pssm[(size_t)i * 32];
    for (int b = 0; b < 20; b++) row[b] = (a < 20) ? clampi8(B62[a][b] + q.bias[i]) : -1;
    row[XC] = -1;
    QCONS[q.gstart + i] = (u8)(a < 20 ? a : XC);
  }
}

// rows: aligned target residue per query position (255 none, 21 gap), nrows x L
static void pssm_from_rows(Query& q, const std::vector<u8>& rows, int nrows) {
  int L = q.len;
  std::vector<int> cnt((size_t)L * 20, 0);
  std::vector<int> kd(L, 0);
  for (int i = 0; i < L; i++)
    if (q.seq[i] < 20) cnt[(size_t)i * 20 + q.seq[i]]++;
  if (P.freezemask)
    for (int r = 0; r < nrows; r++) {
      u8* row = const_cast<u8*>(&rows[(size_t)r * L]);
      for (int i = 0; i < L; i++)
        if (q.masked[i]) row[i] = 255;
    }
  for (int r = 0; r < nrows; r++) {
    const u8* row = &rows[(size_t)r * L];
    for (int i = 0; i < L; i++)
      if (row[i] < 20) cnt[(size_t)i * 20 + row[i]]++;
  }
  std::vector<int> ncov(L, 0);
  for (int i = 0; i < L; i++) {
    int k = 0;
    for (int a = 0; a < 20; a++) {
      k += cnt[(size_t)i * 20 + a] > 0;
      ncov[i] += cnt[(size_t)i * 20 + a];
    }
    kd[i] = k;
  }
  // Henikoff position-based weights
  std::vector<double> w(nrows + 1, 0.0);
  {
    double s = 0;
    int nc = 0;
    for (int i = 0; i < L; i++)
      if (q.seq[i] < 20) {
        s += 1.0 / (kd[i] * (double)cnt[(size_t)i * 20 + q.seq[i]]);
        nc++;
      }
    w[0] = nc ? s / nc : 0;
  }
  for (int r = 0; r < nrows; r++) {
    const u8* row = &rows[(size_t)r * L];
    double s = 0;
    int nc = 0;
    for (int i = 0; i < L; i++)
      if (row[i] < 20) {
        s += 1.0 / (kd[i] * (double)cnt[(size_t)i * 20 + row[i]]);
        nc++;
      }
    w[r + 1] = nc ? s / nc : 0;
  }
  std::vector<double> f((size_t)L * 20, 0.0), wsum(L, 0.0);
  for (int i = 0; i < L; i++)
    if (q.seq[i] < 20) {
      f[(size_t)i * 20 + q.seq[i]] += w[0];
      wsum[i] += w[0];
    }
  for (int r = 0; r < nrows; r++) {
    const u8* row = &rows[(size_t)r * L];
    double wr = w[r + 1];
    for (int i = 0; i < L; i++)
      if (row[i] < 20) {
        // a residue seen in only one row of a well-covered column is weak evidence
        // (and is what an over-extended, non-homologous row contributes): down-weight it
        double x = (cnt[(size_t)i * 20 + row[i]] == 1 && ncov[i] >= 5) ? wr * P.single : wr;
        f[(size_t)i * 20 + row[i]] += x;
        wsum[i] += x;
      }
  }
  // smoothed diversity -> alpha
  std::vector<double> pre(L + 1, 0.0);
  for (int i = 0; i < L; i++) pre[i + 1] = pre[i] + kd[i];
  memset(q.pssm, (i8)-100, (size_t)L * 32);
  for (int i = 0; i < L; i++) {
    i8* row = &q.pssm[(size_t)i * 32];
    row[XC] = -1;
    if (wsum[i] <= 0) {
      for (int b = 0; b < 20; b++) row[b] = -1;
      continue;
    }
    int lo = std::max(0, i - 10), hi = std::min(L, i + 11);
    double kbar = (pre[hi] - pre[lo]) / (hi - lo);
    double alpha = std::max(0.0, kbar - 1.0);
    if (kd[i] <= 1 && cnt[(size_t)i * 20 + (q.seq[i] < 20 ? q.seq[i] : 0)] <= 1) alpha = 0;
    double fi[20];
    for (int a = 0; a < 20; a++) fi[a] = f[(size_t)i * 20 + a] / wsum[i];
    for (int a = 0; a < 20; a++) {
      double g = 0;
      for (int b = 0; b < 20; b++)
        if (fi[b] > 0) g += fi[b] * RMAT[a][b];
      // p_ia / bg_a
      double ratio = (alpha * fi[a] / BG[a] + P.beta * g) / (alpha + P.beta);
      double sc = log(std::max(ratio, 1e-6)) / LAMBDA_U;
      row[a] = clampi8(sc + q.bias[i]);
    }
    int bestA = q.seq[i] < 20 ? q.seq[i] : 0;
    for (int a = 0; a < 20; a++)
      if (row[a] > row[bestA]) bestA = a;
    QCONS[q.gstart + i] = (u8)bestA;
  }
}

// ---------------------------------------------------------------- k-mer index
struct KIndex {
  int k = 0, T = 0;
  u32 nk = 0;
  Big<u32> off; // bucket i = [off[i-1], off[i]) after fill (off[-1] = 0)
  Big<u32> ent;
  inline u32 lo(u32 i) const { return i ? off[i - 1] : 0; }
  inline u32 hi(u32 i) const { return off[i]; }
};

struct KEnum {
  int k, T;
  int rem[9];
  template <class F>
  void rec(int d, int s, u32 idx, const u8* o, const i8* c, F& f) {
    if (d == k - 1) {
      for (int r = 0; r < 20; r++) {
        if (s + c[r] < T) break;
        f(idx * 20 + o[r]);
      }
      return;
    }
    for (int r = 0; r < 20; r++) {
      int s2 = s + c[r];
      if (s2 + rem[d + 1] < T) break;
      rec(d + 1, s2, idx * 20 + o[r], o + 20, c + 20, f);
    }
  }
};

template <class F>
static void enum_query(const Query& q, int k, int T, std::vector<u8>& ord, std::vector<i8>& sc,
                       F&& f) {
  int L = q.len;
  if (L < k || !ACTIVE[&q - QS.data()]) return;
  ord.resize((size_t)L * 20);
  sc.resize((size_t)L * 20);
  for (int i = 0; i < L; i++) {
    const i8* row = &q.pssm[(size_t)i * 32];
    u8* o = &ord[(size_t)i * 20];
    i8* c = &sc[(size_t)i * 20];
    for (int a = 0; a < 20; a++) {
      int j = a;
      while (j > 0 && c[j - 1] < row[a]) {
        c[j] = c[j - 1];
        o[j] = o[j - 1];
        j--;
      }
      c[j] = row[a];
      o[j] = a;
    }
  }
  KEnum E;
  E.k = k;
  E.T = T;
  int msum = 0; // number of masked positions in window
  for (int j = 0; j < k - 1; j++) msum += q.masked[j];
  for (int i = 0; i + k <= L; i++) {
    msum += q.masked[i + k - 1];
    bool skip = msum > 0;
    msum -= q.masked[i];
    if (skip) continue;
    E.rem[k] = 0;
    for (int j = k - 1; j >= 0; j--) E.rem[j] = E.rem[j + 1] + sc[(size_t)(i + j) * 20];
    if (E.rem[0] < T) continue;
    u32 g = (u32)(q.gstart + i);
    auto cb = [&](u32 idx) { f(idx, g); };
    E.rec(0, 0, 0, &ord[(size_t)i * 20], &sc[(size_t)i * 20], cb);
  }
}

static void build_index(KIndex& ix, int k, int T, size_t qlo, size_t qhi) {
  ix.k = k;
  u32 nk = 1;
  for (int i = 0; i < k; i++) nk *= 20;
  ix.nk = nk;
  size_t Qn = qhi - qlo;
  for (;; T++) {
    ix.off.alloc((size_t)nk + 1);
    u32* cnt = ix.off.data();
    std::atomic<u64> total(0);
    parfor(Qn, 4, [&](int, size_t a, size_t b) {
      std::vector<u8> ord;
      std::vector<i8> sc;
      u64 loc = 0;
      for (size_t qi = qlo + a; qi < qlo + b; qi++)
        enum_query(QS[qi], k, T, ord, sc, [&](u32 idx, u32) {
          __atomic_fetch_add(&cnt[idx], 1, __ATOMIC_RELAXED);
          loc++;
        });
      total += loc;
    });
    if ((double)total.load() <= 4.0e9) {
      ix.T = T;
      u64 run = 0;
      for (u32 i = 0; i < nk; i++) {
        u32 c = cnt[i];
        cnt[i] = (u32)run;
        run += c;
      }
      ix.ent.alloc(run);
      break;
    }
    logmsg("index: T=%d gives %.3g entries > cap, raising T", T, (double)total.load());
  }
  u32* cur = ix.off.data();
  u32* ent = ix.ent.data();
  parfor(Qn, 4, [&](int, size_t a, size_t b) {
    std::vector<u8> ord;
    std::vector<i8> sc;
    for (size_t qi = qlo + a; qi < qlo + b; qi++)
      enum_query(QS[qi], k, ix.T, ord, sc, [&](u32 idx, u32 g) {
        u32 p = __atomic_fetch_add(&cur[idx], 1, __ATOMIC_RELAXED);
        ent[p] = g;
      });
  });
}

// ---------------------------------------------------------------- scan
struct Cand {
  u32 t;
  int diag;
  int score;
};
struct Slot {
  u32 diag, last; // last = last hit position or end of the last extension (running coords)
};
struct QCands {
  std::atomic<bool> lk{false};
  std::vector<Cand> v;
};
struct ScanTL {
  std::vector<Slot> tab;
  u32 base = 1;
  std::vector<u32> idxs;
  u64 nhits = 0, next = 0, ncand = 0, nl1 = 0;
};
static const int SLOT_BITS = 15;

// x-drop ungapped extension in global query coordinates; separator rows / SENT
// residues score -100 and terminate the extension without bounds checks.
static inline int ungapped_ext(const i8* PG, u32 g, const u8* tp, int k, int X, int& rlen) {
  const i8* row = PG + (size_t)g * 32;
  int s = 0;
  for (int j = 0; j < k; j++) s += row[j * 32 + tp[j]];
  int best = s, cur = s, br = k;
  for (int i = k;; i++) {
    cur += row[i * 32 + tp[i]];
    if (cur > best) {
      best = cur;
      br = i + 1;
    } else if (best - cur > X)
      break;
  }
  cur = best;
  int bl = best;
  for (int i = -1;; i--) {
    cur += row[i * 32 + tp[i]];
    if (cur > bl)
      bl = cur;
    else if (bl - cur > X)
      break;
  }
  rlen = br;
  return bl;
}

static void scan_db(const SeqDB& db, const KIndex& ix, std::vector<ScanTL>& tls,
                    std::vector<QCands>& qc, std::vector<std::atomic<int>>& qthr) {
  const int k = ix.k;
  u32 pw = 1;
  for (int i = 0; i < k - 1; i++) pw *= 20;
  const u32* off = ix.off.data();
  const u32* ent = ix.ent.data();
  const i8* PG = PSSM_G.data();
  const u32 INV = 0xFFFFFFFFu;
  const size_t capN = (size_t)P.nalign;
  const int X = P.xdrop, minthr = P.ungThr;
  const bool twohit = P.twohit;
  const u32 mind = P.mind, Wspan = (u32)std::max(0, P.W - P.mind);
  const int l1w = P.l1w, l1thr = P.l1w > 0 ? (int)(P.l1frac * P.ungThr) : -100000;
  const u8* QC = QCONS;
  const int SH = 32 - SLOT_BITS;
  parfor(db.n(), 256, [&](int tid, size_t a, size_t b) {
    ScanTL& tl = tls[tid];
    Slot* tab = tl.tab.data();
    u64 nh = 0, nx = 0, nc = 0, n1 = 0;
    struct Trig {
      u32 g, d, pos, si;
    };
    const int CAPA = 512;
    Trig bufA[CAPA + 1], bufB[CAPA + 1];
    for (size_t t = a; t < b; t++) {
      int n = (int)db.len[t];
      if (n < k) continue;
      const u8* s = db.seq + db.off[t];
      if (tl.base > 0xE0000000u) {
        memset((void*)tab, 0, sizeof(Slot) << SLOT_BITS);
        tl.base = 1;
      }
      const u32 base = tl.base;
      int m = n - k + 1;
      if ((int)tl.idxs.size() < m + 16) tl.idxs.resize(m + 16);
      u32* idxs = tl.idxs.data();
      {
        u32 idx = 0;
        int valid = 0;
        for (int j = 0; j < n; j++) {
          u8 c = s[j];
          if (c >= 20) {
            valid = 0;
            idx = 0;
          } else {
            if (valid >= k) idx -= (u32)s[j - k] * pw;
            idx = idx * 20 + c;
            valid++;
          }
          if (j >= k - 1) idxs[j - k + 1] = (valid >= k) ? idx : INV;
        }
        for (int j = m; j < m + 16; j++) idxs[j] = INV;
      }
      int na = 0;
      auto process = [&]() {
        // stage 2: cheap fixed-window score on the consensus sequence
        int nb = 0;
        if (l1thr > -100000) {
          for (int i = 0; i < na; i++) __builtin_prefetch(QC + bufA[i].g - 16);
          for (int i = 0; i < na; i++) {
            const Trig& tr = bufA[i];
            const Slot& sl = tab[tr.si];
            if (sl.diag == tr.d && sl.last > base + tr.pos) continue;
            const u8* qp = QC + tr.g;
            const u8* tp = s + tr.pos;
            int sc = 0;
            for (int j = 0; j < k; j++) sc += M32[qp[j] * 32 + tp[j]];
            int cur = 0, br = 0, bl = 0;
            for (int j = k; j < k + l1w; j++) {
              cur += M32[qp[j] * 32 + tp[j]];
              br = cur > br ? cur : br;
            }
            cur = 0;
            for (int j = 1; j <= l1w; j++) {
              cur += M32[qp[-j] * 32 + tp[-j]];
              bl = cur > bl ? cur : bl;
            }
            if (sc + br + bl < l1thr) continue;
            const char* pr = (const char*)(PG + (size_t)tr.g * 32);
            __builtin_prefetch(pr - 128);
            __builtin_prefetch(pr - 64);
            __builtin_prefetch(pr);
            __builtin_prefetch(pr + 64);
            __builtin_prefetch(pr + 128);
            __builtin_prefetch(pr + 192);
            __builtin_prefetch(pr + 256);
            bufB[nb++] = tr;
          }
          n1 += na;
        } else {
          for (int i = 0; i < na; i++) {
            __builtin_prefetch((const char*)(PG + (size_t)bufA[i].g * 32));
            bufB[nb++] = bufA[i];
          }
        }
        na = 0;
        // stage 3: x-drop ungapped extension on the PSSM
        for (int i = 0; i < nb; i++) {
          const Trig& tr = bufB[i];
          Slot& sl = tab[tr.si];
          bool mine = sl.diag == tr.d && sl.last >= base;
          if (mine && sl.last > base + tr.pos) continue;
          int rl;
          int sc = ungapped_ext(PG, tr.g, s + tr.pos, k, X, rl);
          nx++;
          if (mine) {
            u32 e = base + tr.pos + rl;
            if (e > sl.last) sl.last = e;
          }
          if (sc < minthr) continue;
          u32 qi = G2Q[tr.g];
          if (sc < qthr[qi].load(std::memory_order_relaxed)) continue;
          int qpos = (int)(tr.g - QS[qi].gstart);
          QCands& c = qc[qi];
          while (c.lk.exchange(true, std::memory_order_acquire)) {
          }
          c.v.push_back(Cand{(u32)t, (int)tr.pos - qpos, sc});
          if (c.v.size() >= 2 * capN) {
            std::nth_element(c.v.begin(), c.v.begin() + capN, c.v.end(),
                             [](const Cand& x, const Cand& y) { return x.score > y.score; });
            int thr = c.v[capN].score;
            c.v.resize(capN);
            if (thr > qthr[qi].load(std::memory_order_relaxed)) qthr[qi].store(thr);
          }
          c.lk.store(false, std::memory_order_release);
          nc++;
        }
      };
      for (int pos = 0; pos < m; pos++) {
        u32 x8 = idxs[pos + 12];
        if (x8 != INV) __builtin_prefetch(&off[x8 ? x8 - 1 : 0]);
        u32 x4 = idxs[pos + 6];
        if (x4 != INV) {
          const u32* ep = &ent[off[x4 ? x4 - 1 : 0]];
          __builtin_prefetch(ep);
          __builtin_prefetch(ep + 16);
        }
        u32 idx = idxs[pos];
        if (idx == INV) continue;
        u32 lo = idx ? off[idx - 1] : 0, hi = off[idx];
        const u32 p = base + pos, nd = (u32)(n - pos);
        nh += hi - lo;
        // stage 1: branch-free diagonal bookkeeping; triggers are appended to bufA
        for (u32 e = lo; e < hi; e++) {
          u32 g = ent[e];
          u32 d = g + nd;
          u32 si = (d * 0x9E3779B1u) >> SH;
          Slot sl = tab[si];
          bool same = (sl.diag == d) & (sl.last >= base);
          bool covered = same & (sl.last > p);
          u32 delta = p - sl.last;
          bool trig = twohit ? (same & !covered & ((u32)(delta - mind) <= Wspan)) : !covered;
          tab[si].diag = d;
          tab[si].last = covered ? sl.last : p;
          bufA[na] = Trig{g, d, (u32)pos, si};
          na += trig;
          if (na >= CAPA) process();
        }
        // flush at least every 8 positions (< W) so a buffered trigger is never shadowed
        // by a later non-trigger hit on the same diagonal
        if (na >= 64 || ((pos & 7) == 7 && na > 0)) process();
      }
      process();
      tl.base = base + n + 1;
    }
    tl.nhits += nh;
    tl.nl1 += n1;
    tl.next += nx;
    tl.ncand += nc;
  });
}

// ---------------------------------------------------------------- Smith-Waterman
struct AlnTL {
  std::vector<i16> prof, H0, H1, E;
  std::vector<int> sh, se;
  std::vector<u8> tb, rows, rbuf;
  std::vector<int> bh, bf, bh2, bf2, path;
  std::vector<Cand> cands;
  std::vector<i8> rpssm;
  std::vector<i16> rprof;
  int segLen = 0;
};

#ifdef __AVX2__
static inline __m256i shl1(__m256i a) {
  __m256i t = _mm256_permute2x128_si256(a, a, 0x08);
  return _mm256_alignr_epi8(a, t, 14);
}
static void build_prof(const i8* pssm, int L, std::vector<i16>& prof, int& segLen) {
  segLen = (L + 15) / 16;
  prof.assign((size_t)21 * segLen * 16, 0);
  for (int c = 0; c < 21; c++)
    for (int i = 0; i < segLen; i++)
      for (int l = 0; l < 16; l++) {
        int qp = i + l * segLen;
        prof[((size_t)c * segLen + i) * 16 + l] = qp < L ? pssm[(size_t)qp * 32 + c] : 0;
      }
}
static int sw_score(const i16* prof, int segLen, const u8* t, int n, AlnTL& tl) {
  size_t sz = (size_t)segLen * 16;
  if (tl.H0.size() < sz + 32) {
    tl.H0.resize(sz + 32);
    tl.H1.resize(sz + 32);
    tl.E.resize(sz + 32);
  }
  memset(tl.H0.data(), 0, sz * 2);
  memset(tl.H1.data(), 0, sz * 2);
  memset(tl.E.data(), 0, sz * 2);
  __m256i* pvHLoad = (__m256i*)tl.H0.data();
  __m256i* pvHStore = (__m256i*)tl.H1.data();
  __m256i* pvE = (__m256i*)tl.E.data();
  const __m256i vGo = _mm256_set1_epi16(GAPO), vGe = _mm256_set1_epi16(GAPE);
  __m256i vMax = _mm256_setzero_si256();
  for (int j = 0; j < n; j++) {
    const __m256i* vP = (const __m256i*)(prof + (size_t)t[j] * sz);
    __m256i vF = _mm256_setzero_si256();
    __m256i vH = shl1(_mm256_loadu_si256(pvHStore + segLen - 1));
    std::swap(pvHLoad, pvHStore);
    for (int i = 0; i < segLen; i++) {
      vH = _mm256_adds_epi16(vH, _mm256_loadu_si256(vP + i));
      __m256i e = _mm256_loadu_si256(pvE + i);
      vH = _mm256_max_epi16(vH, e);
      vH = _mm256_max_epi16(vH, vF);
      vMax = _mm256_max_epi16(vMax, vH);
      _mm256_storeu_si256(pvHStore + i, vH);
      vH = _mm256_subs_epu16(vH, vGo);
      e = _mm256_subs_epu16(e, vGe);
      e = _mm256_max_epi16(e, vH);
      _mm256_storeu_si256(pvE + i, e);
      vF = _mm256_subs_epu16(vF, vGe);
      vF = _mm256_max_epi16(vF, vH);
      vH = _mm256_loadu_si256(pvHLoad + i);
    }
    for (int kk = 0; kk < 16; kk++) {
      vF = shl1(vF);
      for (int i = 0; i < segLen; i++) {
        vH = _mm256_loadu_si256(pvHStore + i);
        vH = _mm256_max_epi16(vH, vF);
        _mm256_storeu_si256(pvHStore + i, vH);
        vH = _mm256_subs_epu16(vH, vGo);
        vF = _mm256_subs_epu16(vF, vGe);
        if (!_mm256_movemask_epi8(_mm256_cmpgt_epi16(vF, vH))) goto done;
      }
    }
  done:;
  }
  i16 tmp[16];
  _mm256_storeu_si256((__m256i*)tmp, vMax);
  int best = 0;
  for (int i = 0; i < 16; i++) best = std::max(best, (int)tmp[i]);
  return best;
}
#else
static void build_prof(const i8* pssm, int L, std::vector<i16>& prof, int& segLen) {
  segLen = L;
  prof.assign((size_t)L * 32, 0);
  for (size_t i = 0; i < (size_t)L * 32; i++) prof[i] = pssm[i];
}
static int sw_score(const i16* prof, int L, const u8* t, int n, AlnTL& tl) {
  tl.sh.assign(L + 1, 0);
  tl.se.assign(L + 1, 0);
  int best = 0;
  for (int j = 0; j < n; j++) {
    int c = t[j], diag = 0, f = 0, hleft = 0;
    for (int i = 0; i < L; i++) {
      int e = std::max(tl.se[i + 1] - GAPE, tl.sh[i + 1] - GAPO);
      f = std::max(f - GAPE, hleft - GAPO);
      int h = std::max(std::max(0, diag + prof[(size_t)i * 32 + c]), std::max(e, f));
      diag = tl.sh[i + 1];
      tl.sh[i + 1] = h;
      tl.se[i + 1] = e;
      hleft = h;
      if (h > best) best = h;
    }
  }
  return best;
}
#endif

// banded local alignment with traceback; arow[i] = target residue aligned to query pos i
static int banded_tb(const i8* pssm, int L, const u8* t, int n, int diag, int W, AlnTL& tl,
                     u8* arow) {
  const int bw = 2 * W + 1, NEG = -1000000;
  tl.tb.resize((size_t)L * bw);
  tl.bh.assign(bw, 0);
  tl.bf.assign(bw, NEG);
  tl.bh2.assign(bw, 0);
  tl.bf2.assign(bw, NEG);
  int* hp = tl.bh.data();
  int* fp = tl.bf.data();
  int* hc = tl.bh2.data();
  int* fc = tl.bf2.data();
  int best = 0, bi = -1, bb = -1;
  for (int i = 0; i < L; i++) {
    const i8* row = pssm + (size_t)i * 32;
    u8* tbr = &tl.tb[(size_t)i * bw];
    int e = NEG;
    int j0 = i + diag - W;
    for (int b = 0; b < bw; b++) {
      int j = j0 + b;
      if (j < 0 || j >= n) {
        hc[b] = 0;
        fc[b] = NEG;
        e = NEG;
        tbr[b] = 0;
        continue;
      }
      u8 code = 0;
      int dsc = hp[b] + row[t[j]];
      int f = NEG;
      if (b + 1 < bw) {
        int fo = hp[b + 1] - GAPO, fe = fp[b + 1] - GAPE;
        if (fe > fo) {
          f = fe;
          code |= 8;
        } else
          f = fo;
      }
      int ev = NEG;
      if (b > 0) {
        int eo = hc[b - 1] - GAPO, ee = e - GAPE;
        if (ee > eo) {
          ev = ee;
          code |= 4;
        } else
          ev = eo;
      }
      e = ev;
      int h = 0, src = 0;
      if (dsc > h) {
        h = dsc;
        src = 1;
      }
      if (ev > h) {
        h = ev;
        src = 2;
      }
      if (f > h) {
        h = f;
        src = 3;
      }
      hc[b] = h;
      fc[b] = f;
      tbr[b] = code | src;
      if (h > best) {
        best = h;
        bi = i;
        bb = b;
      }
    }
    std::swap(hp, hc);
    std::swap(fp, fc);
  }
  memset(arow, 255, (size_t)std::max(L, 0));
  if (bi < 0) return 0;
  // path, collected from the alignment end backwards: (query pos, residue, score of the step)
  std::vector<int>& path = tl.path;
  path.clear();
  int i = bi, b = bb, state = 0, pend = 0;
  while (i >= 0 && b >= 0 && b < bw) {
    u8 c = tl.tb[(size_t)i * bw + b];
    int j = i + diag - W + b;
    if (state == 0) {
      int src = c & 3;
      if (src == 0) break;
      if (src == 1) {
        path.push_back(i);
        path.push_back(t[j]);
        path.push_back(pssm[(size_t)i * 32 + t[j]] + pend);
        pend = 0;
        i--;
      } else
        state = src == 2 ? 1 : 2;
    } else if (state == 1) { // E: gap in query, consume target residue
      if (!(c & 4)) {
        state = 0;
        pend -= GAPO;
      } else
        pend -= GAPE;
      b--;
    } else { // F: gap in target, consume query residue
      int sc = -GAPE;
      if (!(c & 8)) {
        state = 0;
        sc = -GAPO;
      }
      path.push_back(i);
      path.push_back(21);
      path.push_back(sc + pend);
      pend = 0;
      i--;
      b++;
    }
  }
  // forward pass: keep maximal segments that never drop more than `drop` below their running
  // maximum (removes junk bridges between unrelated high-scoring pieces and ragged ends)
  const int drop = P.tbdrop, minseg = P.tbminseg;
  int np = (int)path.size() / 3;
  int cur = 0, mx = 0, segStart = np - 1, mxAt = -1;
  const int trim = P.tbtrim;
  auto emit = [&](int from, int to) { // path indices, from >= to (forward order = decreasing idx)
    // trim both ends: drop the leading / trailing stretch that contributes <= trim to the score
    // (zero-drift over-extension into unrelated flanking sequence)
    int tot = 0;
    for (int x = from; x >= to; x--) tot += path[x * 3 + 2];
    int c = 0, a = from, e = to;
    for (int x = from; x >= to; x--) {
      c += path[x * 3 + 2];
      if (c <= trim) a = x - 1;
    }
    c = 0;
    for (int x = from; x >= to; x--) {
      c += path[x * 3 + 2];
      if (c >= tot - trim) {
        e = x;
        break;
      }
    }
    for (int x = a; x >= e; x--) arow[path[x * 3]] = (u8)path[x * 3 + 1];
  };
  for (int x = np - 1; x >= 0; x--) {
    cur += path[x * 3 + 2];
    if (cur > mx) {
      mx = cur;
      mxAt = x;
    }
    if (cur <= 0 || mx - cur > drop) {
      if (mxAt >= 0 && mx >= minseg) emit(segStart, mxAt);
      if (mxAt >= 0 && mx - cur > drop) x = mxAt; // restart right after the segment end
      cur = 0;
      mx = 0;
      mxAt = -1;
      segStart = x - 1;
    }
  }
  if (mxAt >= 0 && mx >= minseg) emit(segStart, mxAt);
  return best;
}

// ---------------------------------------------------------------- main pipeline
struct Hit {
  u32 t;
  int diag;
  int score;
  float adj; // ranking score (bits, possibly adjusted)
  float inc; // score used for profile inclusion (stricter reverse-sequence null)
};

static inline double bits_of(double s) { return (LAMBDA_G * s - log(K_G)) / M_LN2; }

int main(int argc, char** argv) {
  T0 = now();
  if (argc == 2 && strcmp(argv[1], "--selftest") == 0) {
    // used by run.sh to check that this build's instruction set runs on the current CPU
    init_tables();
    const char* a = "MKVLAAGIVGLLLAQWERTYHHNCDEFGSPMKVLAAGIVGLLLAQWERTYHHNCDEFGSP";
    std::vector<u8> q;
    for (const char* p = a; *p; p++) q.push_back(ENC[(u8)*p]);
    int L = (int)q.size(), expect = 0;
    std::vector<i8> pssm((size_t)L * 32, (i8)-100);
    for (int i = 0; i < L; i++) {
      for (int b = 0; b < 20; b++) pssm[(size_t)i * 32 + b] = B62[q[i]][b];
      pssm[(size_t)i * 32 + XC] = -1;
      expect += B62[q[i]][q[i]];
    }
    AlnTL tl;
    build_prof(pssm.data(), L, tl.prof, tl.segLen);
    int sc = sw_score(tl.prof.data(), tl.segLen, q.data(), L, tl);
    printf("selftest %d %d\n", sc, expect);
    return sc == expect ? 0 : 1;
  }
  if (argc < 5) {
    fprintf(stderr, "usage: %s queries.faa db.faa out.tsv threads [key=value...]\n", argv[0]);
    return 2;
  }
  NT = std::max(1, atoi(argv[4]));
  init_tables();
  SeqDB qdb, db;
  load_fasta(argv[1], qdb);
  load_fasta(argv[2], db);
  size_t Qn = qdb.n(), Dn = db.n();
  logmsg("loaded %zu queries (%llu aa), %zu targets (%llu aa)", Qn, (unsigned long long)qdb.total,
         Dn, (unsigned long long)db.total);
  double work = (double)qdb.total * (double)db.total;
  // the biggest databases have a much longer run-time allowance than the small ones
  if ((double)db.total > 5e9) P.tlimit = 6 * 3600.0;
  bool small = work < 3e13;
  if (getenv("KITTIWAKE_MODE")) small = atoi(getenv("KITTIWAKE_MODE")) == 1; // testing only
  const bool small_mode = small;
  P.incE = 0.01;
  P.lenadj = 2;
  if (small) { // small search: sensitive settings, single-hit seeds
    P.k = 5;
    P.T = 18;
    P.twohit = 0;
    P.ungThr = 22;
    P.nalign = 2000;
    P.iters = 5;
    P.maxEnt = 1.5e9;
    P.bias = 0.5;
    P.beta = 10;
    P.tbtrim = 0; // domain-sized targets: no flanking sequence to over-extend into
    P.tbdrop = 100000;
    P.tbminseg = 0;
  } else { // large search: two-hit seeds, seeding depth scaled to the search space
    P.k = 6;
    P.T = 23;
    P.twohit = 1;
    P.ungThr = -1; // derived from database size below
    P.nalign = 5000;
    P.iters = 3;
    P.maxEnt = 1.3e9;
    P.bias = 1.0;
    P.beta = 7;
    P.revnull = 1;
    P.revmargin = 8;
    P.revmargin_inc = 1;
    P.freezemask = 1;
    P.l1frac = 0.7;
    // index entries per query residue (sets the k-mer score threshold in every iteration)
    // (profile iterations hit far fewer random k-mers per entry, so they get a deeper index)
    double e = work < 1.2e16 ? 1100 : (work < 6e16 ? 700 : 420);
    P.epra = e;
    P.eprb = P.epr = 1.6 * e;
  }
  for (int i = 5; i < argc; i++) {
    char* eq = strchr(argv[i], '=');
    if (!eq) continue;
    std::string key(argv[i], eq - argv[i]);
    double v = atof(eq + 1);
#define OPT(name)                                                                                \
  if (key == #name) P.name = (decltype(P.name))v;
    OPT(k) OPT(T) OPT(twohit) OPT(W) OPT(mind) OPT(xdrop) OPT(ungThr) OPT(nalign) OPT(iters)
    OPT(maxhits) OPT(brute) OPT(maxinc) OPT(tbW) OPT(incE) OPT(repE) OPT(beta) OPT(maxEnt)
    OPT(bias) OPT(lenadj) OPT(revnull) OPT(mask) OPT(l1w) OPT(l1frac) OPT(Ta) OPT(Tb) OPT(revw) OPT(revmargin) OPT(epr) OPT(epra) OPT(eprb) OPT(maxcells) OPT(tbdrop) OPT(tbminseg) OPT(tbtrim) OPT(skipconv) OPT(single) OPT(tlimit) OPT(revmargin_inc) OPT(freezemask)
#undef OPT
  }
  FILE* fo = fopen(argv[3], "w");
  if (!fo) die("cannot open output");
  if (!Qn || !Dn) {
    fclose(fo);
    return 0;
  }
  // queries
  QS.resize(Qn);
  QTOT = 1;
  for (size_t i = 0; i < Qn; i++) {
    QS[i].len = qdb.len[i];
    QS[i].seq = qdb.seq + qdb.off[i];
    QS[i].gstart = QTOT;
    QTOT += qdb.len[i] + 1;
  }
  if (QTOT > 0xF0000000ull) die("query set too large");
  G2Q.assign(QTOT + 1, 0);
  PSSM_G.assign((size_t)(QTOT + 2) * 32, (i8)-100);
  QCONS_V.assign(QTOT + 128, SENT);
  QCONS = QCONS_V.data() + 64;
  for (size_t i = 0; i < Qn; i++) QS[i].pssm = PSSM_G.data() + (size_t)QS[i].gstart * 32;
  if (P.ungThr < 0) {
    // ungapped score at which ~nalign random segments per query are expected, minus a margin
    double mbar = (double)qdb.total / Qn;
    double s0 = log(0.134 * mbar * (double)db.total / P.nalign) / LAMBDA_U;
    P.ungThr = std::max(30, (int)(s0 - 8));
  }
  logmsg("params: k=%d T=%d twohit=%d ungThr=%d nalign=%d iters=%d", P.k, P.T, P.twohit, P.ungThr,
         P.nalign, P.iters);
  parfor(Qn, 16, [&](int, size_t a, size_t b) {
    for (size_t i = a; i < b; i++) {
      for (u64 g = QS[i].gstart; g <= QS[i].gstart + QS[i].len; g++) G2Q[g] = (u32)i;
      query_static(QS[i]);
      pssm_from_seq(QS[i]);
    }
  });
  std::vector<std::vector<Hit>> hits(Qn);
  ACTIVE.assign(Qn, 1);
  std::vector<u64> sig(Qn, 0);
  std::vector<AlnTL> atl(NT);
  const double dbres = (double)db.total;

  double iterDur = 0;
  for (int it = 0; it < P.iters; it++) {
    // wall-clock safety net: never start an iteration that could run past the time limit
    // (the hits of the previous iteration are already a complete, sorted result)
    if (it > 0 && now() - T0 + 1.5 * iterDur > P.tlimit) {
      logmsg("time limit: stopping after %d iteration(s)", it);
      break;
    }
    const double iterStart = now();
    bool last = (it == P.iters - 1);
    std::vector<QCands> qc(Qn);
    if (!P.brute) {
      std::vector<ScanTL> tls(NT);
      for (auto& t : tls) t.tab.assign((size_t)1 << SLOT_BITS, Slot{0, 0});
      std::vector<std::atomic<int>> qthr(Qn);
      for (size_t i = 0; i < Qn; i++) qthr[i].store(P.ungThr);
      // estimate index size from a sample of queries, then split queries into batches
      int T = P.T;
      if (!last && it == 0 && P.Ta > 0) T = P.Ta;
      if (!last && it > 0 && P.Tb > 0) T = P.Tb;
      size_t nb = 1;
      u64 actres = 0;
      {
        // index entries per query residue at threshold Tx, estimated on a sample of queries
        auto est_epr = [&](int Tx) {
          std::atomic<u64> se(0), sr(0);
          size_t step = std::max<size_t>(1, Qn / 256);
          parfor((Qn + step - 1) / step, 1, [&](int, size_t a, size_t) {
            std::vector<u8> ord;
            std::vector<i8> sc;
            u64 loc = 0;
            if (!ACTIVE[a * step]) return;
            enum_query(QS[a * step], P.k, Tx, ord, sc, [&](u32, u32) { loc++; });
            se += loc;
            sr += QS[a * step].len;
          });
          return (double)se.load() / std::max<u64>(1, sr.load());
        };
        for (size_t i = 0; i < Qn; i++)
          if (ACTIVE[i]) actres += QS[i].len;
        double target = last ? P.epr : (it == 0 ? P.epra : P.eprb);
        double e1;
        if (target > 0) { // lowest threshold whose index stays within the entry budget
          T = 34;
          e1 = est_epr(T);
          while (T > 14) {
            double e2 = est_epr(T - 1);
            if (e2 > target * 1.1) break;
            T--;
            e1 = e2;
          }
        } else
          e1 = est_epr(T);
        double est = e1 * (double)actres;
        nb = (size_t)std::max(1.0, ceil(est / P.maxEnt));
        nb = std::min(nb, Qn);
        logmsg("iter %d: est. index entries %.3g (%.0f per residue, %.0f%% of queries active) -> %zu batch(es)",
               it, est, e1, 100.0 * (double)actres / (double)qdb.total, nb);
      }
      u64 acc = 0;
      size_t qlo = 0;
      for (size_t bi = 0; bi < nb; bi++) {
        size_t qhi = qlo;
        u64 target = (u64)((double)actres * (bi + 1) / nb);
        while (qhi < Qn && (acc < target || bi == nb - 1)) {
          if (ACTIVE[qhi]) acc += QS[qhi].len;
          qhi++;
        }
        if (qhi == qlo || actres == 0) continue;
        KIndex ix;
        build_index(ix, P.k, T, qlo, qhi);
        logmsg("iter %d batch %zu: queries %zu-%zu index k=%d T=%d entries=%zu", it, bi, qlo, qhi,
               ix.k, ix.T, ix.ent.size());
        scan_db(db, ix, tls, qc, qthr);
        qlo = qhi;
      }
      u64 nh = 0, nx = 0, nc = 0, n1 = 0;
      for (auto& t : tls) {
        n1 += t.nl1;
        nh += t.nhits;
        nx += t.next;
        nc += t.ncand;
      }
      logmsg("iter %d: scan done: seed hits=%.3g l1checks=%.3g extensions=%.3g candidates=%.3g", it,
             (double)nh, (double)n1, (double)nx, (double)nc);
    }
    std::atomic<u64> nsw(0), ninc(0), ncells(0);
    parfor(Qn, 1, [&](int tid, size_t qa, size_t) {
      AlnTL& tl = atl[tid];
      Query& q = QS[qa];
      int L = q.len;
      std::vector<Hit>& hv = hits[qa];
      if (L == 0 || !ACTIVE[qa]) return;
      std::vector<Cand>& cs = tl.cands;
      cs.clear();
      if (P.brute) {
        for (size_t t = 0; t < Dn; t++) cs.push_back(Cand{(u32)t, FULLDIAG, 0});
      } else {
        cs.swap(qc[qa].v);
        std::sort(cs.begin(), cs.end(), [](const Cand& x, const Cand& y) {
          return x.t != y.t ? x.t < y.t : x.score > y.score;
        });
        size_t w = 0;
        for (size_t i = 0; i < cs.size(); i++)
          if (i == 0 || cs[i].t != cs[i - 1].t) cs[w++] = cs[i];
        cs.resize(w);
        if (cs.size() > (size_t)P.nalign) {
          std::nth_element(cs.begin(), cs.begin() + P.nalign, cs.end(),
                           [](const Cand& x, const Cand& y) { return x.score > y.score; });
          cs.resize(P.nalign);
        }
        // previous-iteration hits are always re-scored
        if (!hv.empty()) {
          for (const Hit& h : hv) cs.push_back(Cand{h.t, h.diag, INT_MAX});
          std::sort(cs.begin(), cs.end(), [](const Cand& x, const Cand& y) {
            return x.t != y.t ? x.t < y.t : x.score > y.score;
          });
          w = 0;
          for (size_t i = 0; i < cs.size(); i++)
            if (i == 0 || cs[i].t != cs[i - 1].t) cs[w++] = cs[i];
          cs.resize(w);
        }
      }
      hv.clear();
      build_prof(q.pssm, L, tl.prof, tl.segLen);
      u64 cells = 0;
      const double qcorr = P.lenadj ? 0.5 * P.lenadj * log2(std::max(L, 30) / 300.0) : 0.0;
      const double lsp = log2((double)L * dbres) - qcorr; // log2 search space
      const double minbits = lsp - log2(P.repE);
      // previous hits first, then by ungapped score; stop at a per-query cell budget
      std::sort(cs.begin(), cs.end(), [](const Cand& x, const Cand& y) {
        return x.score != y.score ? x.score > y.score : x.t < y.t;
      });
      size_t ndone = 0;
      for (const Cand& c : cs) {
        int n = (int)db.len[c.t];
        const u8* ts = db.seq + db.off[c.t];
        int ws = 0, we = n;
        if (c.diag != FULLDIAG) {
          int B = 48 + L / 4;
          ws = std::max(0, c.diag - B);
          we = std::min(n, c.diag + L + B);
          if (we <= ws) {
            ws = 0;
            we = n;
          }
        }
        if (cells > (u64)P.maxcells) break;
        ndone++;
        int sc = sw_score(tl.prof.data(), tl.segLen, ts + ws, we - ws, tl);
        cells += (u64)(we - ws) * L;
        double adj = bits_of(sc) - qcorr;
        if (P.lenadj) adj -= 0.5 * P.lenadj * log2(std::max(n, 30) / 300.0);
        if (adj < minbits) continue;
        double incadj = adj;
        if (P.revnull) {
          // reverse-sequence null: a hit that scores as well against the reversed target
          // owes its score to composition / repeats, not homology
          int wl = we - ws;
          if ((int)tl.rbuf.size() < wl) tl.rbuf.resize(wl);
          for (int i = 0; i < wl; i++) tl.rbuf[i] = ts[we - 1 - i];
          int rsc = sw_score(tl.prof.data(), tl.segLen, tl.rbuf.data(), wl, tl);
          cells += (u64)wl * L;
          double exc = bits_of(rsc) - (log2((double)L * wl) + P.revmargin);
          double exci = exc + P.revmargin - P.revmargin_inc;
          if (exci > 0) incadj = adj - P.revw * exci;
          if (P.revnull == 2)
            adj -= P.revw * (exc + P.revmargin);
          else if (exc > 0)
            adj -= P.revw * exc;
          incadj = std::min(incadj, adj);
        }
        if (adj < minbits) continue;
        hv.push_back(Hit{c.t, c.diag, sc, (float)adj, (float)std::min(incadj, adj)});
      }
      nsw += ndone;
      ncells += cells;
      std::sort(hv.begin(), hv.end(), [](const Hit& x, const Hit& y) {
        return x.adj != y.adj ? x.adj > y.adj : x.t < y.t;
      });
      if (hv.size() > (size_t)P.maxhits) hv.resize(P.maxhits);
      if (last) return;
      // ---- build next-iteration PSSM from confident hits
      std::vector<u32> inc;
      for (size_t i = 0; i < hv.size(); i++) {
        if (hv[i].inc < lsp - log2(P.incE)) continue;
        const Hit& h = hv[i];
        if ((int)db.len[h.t] == L && memcmp(db.seq + db.off[h.t], q.seq, L) == 0) continue;
        inc.push_back((u32)i);
      }
      {
        // order-independent signature of the included set; unchanged set = converged profile
        u64 sg = 0;
        for (u32 i : inc) {
          u64 x = (u64)hv[i].t * 0x9E3779B97F4A7C15ull;
          x ^= x >> 29;
          sg += x * 0xBF58476D1CE4E5B9ull + 1;
        }
        if (sg == sig[qa] && P.skipconv && (small_mode || it >= 1)) {
          ACTIVE[qa] = 0;
          return;
        }
        sig[qa] = sg;
      }
      if (inc.empty()) return;
      if ((int)inc.size() > P.maxinc) {
        std::vector<u32> sub;
        for (int i = 0; i < P.maxinc; i++) sub.push_back(inc[(size_t)i * inc.size() / P.maxinc]);
        inc.swap(sub);
      }
      tl.rows.assign(inc.size() * (size_t)L, 255);
      int nr = 0;
      int W = std::min(256, P.tbW + L / 16);
      for (u32 hi : inc) {
        const Hit& h = hv[hi];
        int n = (int)db.len[h.t];
        const u8* ts = db.seq + db.off[h.t];
        int diag = h.diag;
        int Wb = W;
        if (diag == FULLDIAG) {
          diag = (n - L) / 2;
          Wb = std::max(W, (n + L) / 2 + 1);
          if ((u64)L * (2 * Wb + 1) > (64u << 20)) continue;
        }
        int s = banded_tb(q.pssm, L, ts, n, diag, Wb, tl, &tl.rows[(size_t)nr * L]);
        if (s < 0.85 * h.score && h.diag != FULLDIAG) {
          int Wb2 = std::min(600, 56 + L / 4);
          if ((u64)L * (2 * Wb2 + 1) <= (64u << 20))
            s = banded_tb(q.pssm, L, ts, n, diag, Wb2, tl, &tl.rows[(size_t)nr * L]);
        }
        if (s > 0) nr++;
      }
      ninc += nr;
      if (nr > 0) pssm_from_rows(q, tl.rows, nr);
    });
    logmsg("iter %d: aligned %.3g candidates (%.3g cells), %.3g profile rows", it,
           (double)nsw.load(), (double)ncells.load(), (double)ninc.load());
    iterDur = now() - iterStart;
  }
  // output
  {
    std::vector<char> ob;
    ob.reserve(1 << 22);
    char line[512];
    u64 nout = 0;
    for (size_t qi = 0; qi < Qn; qi++) {
      const double qcorr =
          P.lenadj ? 0.5 * P.lenadj * log2(std::max(QS[qi].len, 30) / 300.0) : 0.0;
      const double lsp = log2((double)QS[qi].len * dbres) - qcorr;
      const char* qn = qdb.name(qi);
      float prev = 1e30f;
      for (const Hit& h : hits[qi]) {
        float bs = std::min(prev, h.adj);
        double ev = exp2(lsp - (double)bs);
        prev = bs;
        int m = snprintf(line, sizeof line, "%s\t%s\t%.3g\t%.1f\n", qn, db.name(h.t), ev, bs);
        ob.insert(ob.end(), line, line + m);
        nout++;
      }
      if (ob.size() > (1 << 22) - 1024) {
        fwrite(ob.data(), 1, ob.size(), fo);
        ob.clear();
      }
    }
    fwrite(ob.data(), 1, ob.size(), fo);
    fclose(fo);
    logmsg("wrote %llu hits", (unsigned long long)nout);
  }
  return 0;
}
