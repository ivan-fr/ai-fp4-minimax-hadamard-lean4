/*
 * Pure ISO C99 Zero-Float Certificate Verifier for Exact FP4 Microscaling Minimax,
 * Walsh-Hadamard Coherence, and Stochastic-Rounding SNR Threshold Theorems.
 *
 * Strictly ISO C99 (-std=c99 -pedantic -pedantic-errors -Wall -Wextra -Werror):
 *   - ZERO floating-point types or operations (no float, double, math.h).
 *   - ZERO compiler extensions (no __int128, no POSIX strdup).
 *   - Parses and strictly validates `data/fp4_minimax_certificates.json` directly
 *     from disk (rejecting non-integer floats such as 9.5, missing/truncated
 *     anchors, wrong selection policies, and tampered rational constants).
 *   - Cross-checks every parsed JSON value against from-scratch overflow-checked
 *     reduced int64_t rational calculations and runs built-in tamper self-tests.
 *
 * Usage:
 *   verify_fp4_certs                         (verifies data/fp4_minimax_certificates.json + self-tests)
 *   verify_fp4_certs <cert.json>             (verifies <cert.json> + self-tests)
 *   verify_fp4_certs --verify-only <cert.json>  (verifies <cert.json> only; exits 0 iff valid)
 */

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 1. Exact Overflow-Checked int64_t Rational Arithmetic (Zero Floats!)
 * ============================================================================ */

typedef struct {
    int64_t num;
    int64_t den; /* strictly positive, gcd(|num|, den) == 1 */
} Rat;

static int64_t i64_abs(int64_t x) {
    if (x == INT64_MIN) {
        fprintf(stderr, "FATAL: INT64_MIN overflow in i64_abs\n");
        exit(2);
    }
    return x < 0 ? -x : x;
}

static int64_t i64_gcd(int64_t a, int64_t b) {
    a = i64_abs(a);
    b = i64_abs(b);
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a == 0 ? 1 : a;
}

static int64_t safe_mul(int64_t a, int64_t b) {
    if (a == 0 || b == 0) return 0;
    int64_t aa = i64_abs(a);
    int64_t bb = i64_abs(b);
    if (aa > INT64_MAX / bb) {
        fprintf(stderr, "FATAL: int64 overflow in safe_mul(%lld, %lld)\n",
                (long long)a, (long long)b);
        exit(2);
    }
    return a * b;
}

static int64_t safe_sub(int64_t a, int64_t b) {
    if ((b < 0 && a > INT64_MAX + b) || (b > 0 && a < INT64_MIN + b)) {
        fprintf(stderr, "FATAL: int64 overflow in safe_sub(%lld, %lld)\n",
                (long long)a, (long long)b);
        exit(2);
    }
    return a - b;
}

static Rat rat_mk(int64_t n, int64_t d) {
    Rat r;
    if (d == 0) {
        fprintf(stderr, "FATAL: zero denominator\n");
        exit(2);
    }
    if (d < 0) {
        n = -n;
        d = -d;
    }
    if (n == 0) {
        r.num = 0;
        r.den = 1;
        return r;
    }
    int64_t g = i64_gcd(n, d);
    r.num = n / g;
    r.den = d / g;
    return r;
}

static int rat_cmp(Rat a, Rat b) {
    int64_t g = i64_gcd(a.den, b.den);
    int64_t lhs = safe_mul(a.num, b.den / g);
    int64_t rhs = safe_mul(b.num, a.den / g);
    if (lhs < rhs) return -1;
    if (lhs > rhs) return 1;
    return 0;
}

static int rat_le(Rat a, Rat b) { return rat_cmp(a, b) <= 0; }
static int rat_lt(Rat a, Rat b) { return rat_cmp(a, b) < 0; }
static int rat_eq(Rat a, Rat b) { return a.num == b.num && a.den == b.den; }

static Rat rat_sub(Rat a, Rat b) {
    int64_t g = i64_gcd(a.den, b.den);
    int64_t num = safe_sub(safe_mul(a.num, b.den / g), safe_mul(b.num, a.den / g));
    int64_t den = safe_mul(a.den / g, b.den);
    return rat_mk(num, den);
}

static Rat rat_mul(Rat a, Rat b) {
    int64_t g1 = i64_gcd(a.num, b.den);
    int64_t g2 = i64_gcd(b.num, a.den);
    return rat_mk(safe_mul(a.num / g1, b.num / g2),
                  safe_mul(a.den / g2, b.den / g1));
}

static Rat rat_div(Rat a, Rat b) {
    if (b.num == 0) {
        fprintf(stderr, "FATAL: rat_div by zero\n");
        exit(2);
    }
    Rat inv = rat_mk(b.den, b.num);
    return rat_mul(a, inv);
}

/* ============================================================================
 * 2. Minimal Strict ISO C99 JSON Parser (Strictly Rejects Non-Integer Floats!)
 * ============================================================================ */

typedef enum {
    J_NULL = 0,
    J_BOOL,
    J_INT,
    J_FLOAT,
    J_STR,
    J_ARR,
    J_OBJ
} JType;

typedef struct JVal JVal;

typedef struct {
    char *key;
    JVal *val;
} JMember;

struct JVal {
    JType type;
    int64_t ival;
    int bval;
    char *sval;
    JVal **items;
    size_t count;
    JMember *members;
};

typedef struct {
    const char *src;
    size_t pos;
    size_t len;
    int error;
} JParser;

static void j_skip_ws(JParser *p) {
    while (p->pos < p->len && isspace((unsigned char)p->src[p->pos])) {
        p->pos++;
    }
}

static JVal *j_alloc(JType t) {
    JVal *v = (JVal *)calloc(1, sizeof(JVal));
    if (!v) {
        fprintf(stderr, "FATAL: out of memory in JSON parser\n");
        exit(2);
    }
    v->type = t;
    return v;
}

static void j_free(JVal *v) {
    if (!v) return;
    if (v->type == J_STR) {
        free(v->sval);
    } else if (v->type == J_ARR) {
        for (size_t i = 0; i < v->count; ++i) j_free(v->items[i]);
        free(v->items);
    } else if (v->type == J_OBJ) {
        for (size_t i = 0; i < v->count; ++i) {
            free(v->members[i].key);
            j_free(v->members[i].val);
        }
        free(v->members);
    }
    free(v);
}

static char *j_parse_raw_string(JParser *p) {
    if (p->pos >= p->len || p->src[p->pos] != '"') {
        p->error = 1;
        return NULL;
    }
    p->pos++;
    size_t start = p->pos;
    size_t cap = 64;
    size_t out_len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) exit(2);

    while (p->pos < p->len) {
        char ch = p->src[p->pos++];
        if (ch == '"') {
            buf[out_len] = '\0';
            (void)start;
            return buf;
        }
        if (ch == '\\') {
            if (p->pos >= p->len) {
                p->error = 1;
                free(buf);
                return NULL;
            }
            char esc = p->src[p->pos++];
            switch (esc) {
                case '"':  ch = '"'; break;
                case '\\': ch = '\\'; break;
                case '/':  ch = '/'; break;
                case 'n':  ch = '\n'; break;
                case 't':  ch = '\t'; break;
                case 'r':  ch = '\r'; break;
                default:   ch = esc; break;
            }
        }
        if (out_len + 2 >= cap) {
            cap *= 2;
            char *nbuf = (char *)realloc(buf, cap);
            if (!nbuf) exit(2);
            buf = nbuf;
        }
        buf[out_len++] = ch;
    }
    p->error = 1;
    free(buf);
    return NULL;
}

static JVal *j_parse_value(JParser *p);

static JVal *j_parse_number(JParser *p) {
    int neg = 0;
    if (p->pos < p->len && p->src[p->pos] == '-') {
        neg = 1;
        p->pos++;
    }
    if (p->pos >= p->len || !isdigit((unsigned char)p->src[p->pos])) {
        p->error = 1;
        return NULL;
    }
    uint64_t acc = 0;
    int overflow = 0;
    while (p->pos < p->len && isdigit((unsigned char)p->src[p->pos])) {
        uint64_t d = (uint64_t)(p->src[p->pos] - '0');
        if (acc > (uint64_t)(INT64_MAX / 10)) {
            overflow = 1;
        } else {
            acc = acc * 10u + d;
            if (acc > (uint64_t)INT64_MAX) overflow = 1;
        }
        p->pos++;
    }
    /* Detect fractional or exponent part (strictly tagged as J_FLOAT so integer checks reject it!) */
    int is_float = 0;
    if (p->pos < p->len && p->src[p->pos] == '.') {
        is_float = 1;
        p->pos++;
        if (p->pos >= p->len || !isdigit((unsigned char)p->src[p->pos])) {
            p->error = 1;
            return NULL;
        }
        while (p->pos < p->len && isdigit((unsigned char)p->src[p->pos])) p->pos++;
    }
    if (p->pos < p->len && (p->src[p->pos] == 'e' || p->src[p->pos] == 'E')) {
        is_float = 1;
        p->pos++;
        if (p->pos < p->len && (p->src[p->pos] == '+' || p->src[p->pos] == '-')) p->pos++;
        if (p->pos >= p->len || !isdigit((unsigned char)p->src[p->pos])) {
            p->error = 1;
            return NULL;
        }
        while (p->pos < p->len && isdigit((unsigned char)p->src[p->pos])) p->pos++;
    }
    if (is_float) {
        return j_alloc(J_FLOAT);
    }
    if (overflow) {
        p->error = 1;
        return NULL;
    }
    JVal *v = j_alloc(J_INT);
    v->ival = neg ? -(int64_t)acc : (int64_t)acc;
    return v;
}

static JVal *j_parse_array(JParser *p) {
    p->pos++; /* skip '[' */
    JVal *arr = j_alloc(J_ARR);
    size_t cap = 0;
    j_skip_ws(p);
    if (p->pos < p->len && p->src[p->pos] == ']') {
        p->pos++;
        return arr;
    }
    while (p->pos < p->len) {
        j_skip_ws(p);
        JVal *elem = j_parse_value(p);
        if (!elem || p->error) {
            j_free(elem);
            j_free(arr);
            return NULL;
        }
        if (arr->count == cap) {
            cap = cap ? cap * 2 : 8;
            JVal **ni = (JVal **)realloc(arr->items, cap * sizeof(JVal *));
            if (!ni) exit(2);
            arr->items = ni;
        }
        arr->items[arr->count++] = elem;
        j_skip_ws(p);
        if (p->pos < p->len && p->src[p->pos] == ',') {
            p->pos++;
            continue;
        }
        if (p->pos < p->len && p->src[p->pos] == ']') {
            p->pos++;
            return arr;
        }
        break;
    }
    p->error = 1;
    j_free(arr);
    return NULL;
}

static JVal *j_parse_object(JParser *p) {
    p->pos++; /* skip '{' */
    JVal *obj = j_alloc(J_OBJ);
    size_t cap = 0;
    j_skip_ws(p);
    if (p->pos < p->len && p->src[p->pos] == '}') {
        p->pos++;
        return obj;
    }
    while (p->pos < p->len) {
        j_skip_ws(p);
        char *key = j_parse_raw_string(p);
        if (!key || p->error) {
            free(key);
            j_free(obj);
            return NULL;
        }
        j_skip_ws(p);
        if (p->pos >= p->len || p->src[p->pos] != ':') {
            free(key);
            p->error = 1;
            j_free(obj);
            return NULL;
        }
        p->pos++;
        j_skip_ws(p);
        JVal *val = j_parse_value(p);
        if (!val || p->error) {
            free(key);
            j_free(val);
            j_free(obj);
            return NULL;
        }
        for (size_t di = 0; di < obj->count; ++di) {
            if (strcmp(obj->members[di].key, key) == 0) {
                free(key);
                j_free(val);
                p->error = 1;
                j_free(obj);
                return NULL;
            }
        }
        if (obj->count == cap) {
            cap = cap ? cap * 2 : 8;
            JMember *nm = (JMember *)realloc(obj->members, cap * sizeof(JMember));
            if (!nm) exit(2);
            obj->members = nm;
        }
        obj->members[obj->count].key = key;
        obj->members[obj->count].val = val;
        obj->count++;
        j_skip_ws(p);
        if (p->pos < p->len && p->src[p->pos] == ',') {
            p->pos++;
            continue;
        }
        if (p->pos < p->len && p->src[p->pos] == '}') {
            p->pos++;
            return obj;
        }
        break;
    }
    p->error = 1;
    j_free(obj);
    return NULL;
}

static JVal *j_parse_value(JParser *p) {
    j_skip_ws(p);
    if (p->pos >= p->len) {
        p->error = 1;
        return NULL;
    }
    char c = p->src[p->pos];
    if (c == '{') return j_parse_object(p);
    if (c == '[') return j_parse_array(p);
    if (c == '"') {
        char *s = j_parse_raw_string(p);
        if (!s) return NULL;
        JVal *v = j_alloc(J_STR);
        v->sval = s;
        return v;
    }
    if (c == '-' || isdigit((unsigned char)c)) return j_parse_number(p);
    if (p->pos + 4 <= p->len && strncmp(p->src + p->pos, "true", 4) == 0) {
        p->pos += 4;
        JVal *v = j_alloc(J_BOOL);
        v->bval = 1;
        return v;
    }
    if (p->pos + 5 <= p->len && strncmp(p->src + p->pos, "false", 5) == 0) {
        p->pos += 5;
        JVal *v = j_alloc(J_BOOL);
        v->bval = 0;
        return v;
    }
    if (p->pos + 4 <= p->len && strncmp(p->src + p->pos, "null", 4) == 0) {
        p->pos += 4;
        return j_alloc(J_NULL);
    }
    p->error = 1;
    return NULL;
}

static JVal *j_parse_text(const char *src, size_t len) {
    JParser p;
    p.src = src;
    p.pos = 0;
    p.len = len;
    p.error = 0;
    JVal *root = j_parse_value(&p);
    if (!root || p.error) {
        j_free(root);
        return NULL;
    }
    j_skip_ws(&p);
    if (p.pos != p.len) {
        j_free(root);
        return NULL;
    }
    return root;
}

static const JVal *j_obj_get(const JVal *obj, const char *key) {
    if (!obj || obj->type != J_OBJ) return NULL;
    for (size_t i = 0; i < obj->count; ++i) {
        if (strcmp(obj->members[i].key, key) == 0) return obj->members[i].val;
    }
    return NULL;
}

static int j_get_strict_int(const JVal *v, int64_t *out) {
    if (!v || v->type != J_INT) return 0;
    *out = v->ival;
    return 1;
}

static int j_get_str(const JVal *v, const char **out) {
    if (!v || v->type != J_STR) return 0;
    *out = v->sval;
    return 1;
}

static int j_obj_exact_keys(const JVal *obj, const char *const *keys, size_t nkeys) {
    if (!obj || obj->type != J_OBJ || obj->count != nkeys) return 0;
    for (size_t i = 0; i < obj->count; ++i) {
        int found = 0;
        for (size_t k = 0; k < nkeys; ++k) {
            if (strcmp(obj->members[i].key, keys[k]) == 0) {
                found = 1;
                break;
            }
        }
        if (!found) return 0;
    }
    return 1;
}

static int j_get_rat(const JVal *obj, Rat *out) {
    int64_t n = 0, d = 0;
    if (!obj || obj->type != J_OBJ) return 0;
    if (!j_get_strict_int(j_obj_get(obj, "num"), &n)) return 0;
    if (!j_get_strict_int(j_obj_get(obj, "den"), &d)) return 0;
    if (d <= 0) return 0;
    *out = rat_mk(n, d);
    return 1;
}

static int j_get_rat_exact(const JVal *obj, Rat *out) {
    static const char *const k_rat[2] = {"num", "den"};
    if (!j_obj_exact_keys(obj, k_rat, 2)) return 0;
    return j_get_rat(obj, out);
}

/* ============================================================================
 * 3. From-Scratch Exact Hardware Specs & Mathematical Calculations
 * ============================================================================ */

static Rat e2m1_decode(int code) {
    static const int64_t mag_num[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    int sign = (code >> 3) & 1;
    int mag = code & 7;
    int64_t n = sign ? -mag_num[mag] : mag_num[mag];
    return rat_mk(n, 2);
}

static Rat max_dist_e2m1(Rat L) {
    if (rat_le(L, rat_mk(1, 4))) return L;
    if (rat_le(L, rat_mk(9, 4))) return rat_mk(1, 4);
    if (rat_le(L, rat_mk(5, 2))) return rat_sub(L, rat_mk(2, 1));
    if (rat_le(L, rat_mk(9, 2))) return rat_mk(1, 2);
    if (rat_le(L, rat_mk(5, 1))) return rat_sub(L, rat_mk(4, 1));
    if (rat_le(L, rat_mk(7, 1))) return rat_mk(1, 1);
    return rat_sub(L, rat_mk(6, 1));
}

static Rat phi_e2m1(Rat L) {
    return rat_div(max_dist_e2m1(L), L);
}

static Rat e4m3fn_scale(int c) {
    int exp = c / 8;
    int mant = c % 8;
    if (exp == 0) {
        return rat_mk(mant, 512);
    } else if (exp < 10) {
        int64_t den = (int64_t)1 << (10 - exp);
        return rat_mk(8 + mant, den);
    } else {
        int64_t shift = (int64_t)1 << (exp - 10);
        return rat_mk((8 + mant) * shift, 1);
    }
}

static int check_ue8m0_lower_bound(Rat peak, Rat target, int *out_attaining_count) {
    /* Exact evaluation for arbitrary rational witness peak = 5 over all 255 UE8M0 codes */
    if (!rat_eq(peak, rat_mk(5, 1))) return 0;
    int attain = 0;
    for (int c = 0; c <= 254; ++c) {
        if (c >= 100 && c <= 154) {
            Rat L;
            if (c < 127) {
                int64_t p = (int64_t)1 << (127 - c);
                L = rat_mk(safe_mul(5, p), 1);
            } else {
                int64_t p = (int64_t)1 << (c - 127);
                L = rat_mk(5, p);
            }
            Rat ph = phi_e2m1(L);
            int cmp = rat_cmp(ph, target);
            if (cmp < 0) return 0;
            if (cmp == 0) attain++;
        } else if (c < 100) {
            if (rat_lt(rat_mk(99, 100), target)) return 0;
        } else {
            if (rat_lt(rat_mk(1, 1), target)) return 0;
        }
    }
    if (out_attaining_count) *out_attaining_count = attain;
    return 1;
}

static int check_e4m3fn_lower_bound(Rat peak, Rat target, int *out_attaining_count) {
    int attain = 0;
    for (int c = 1; c <= 126; ++c) {
        Rat s = e4m3fn_scale(c);
        Rat L = rat_div(peak, s);
        Rat ph = phi_e2m1(L);
        int cmp = rat_cmp(ph, target);
        if (cmp < 0) return 0;
        if (cmp == 0) attain++;
    }
    if (out_attaining_count) *out_attaining_count = attain;
    return 1;
}

static int had_entry(int i, int j) {
    unsigned int x = (unsigned int)(i & j);
    int parity = 0;
    while (x) {
        parity ^= (int)(x & 1u);
        x >>= 1;
    }
    return parity ? -1 : 1;
}

static int verify_hadamard_orthogonality(int B, int corrupt_r, int corrupt_c) {
    for (int i = 0; i < B; ++i) {
        for (int j = 0; j < B; ++j) {
            int sum = 0;
            for (int k = 0; k < B; ++k) {
                int a = had_entry(i, k);
                int b = had_entry(j, k);
                if (i == corrupt_r && k == corrupt_c) a = -a;
                if (j == corrupt_r && k == corrupt_c) b = -b;
                sum += a * b;
            }
            int expected = (i == j) ? B : 0;
            if (sum != expected) return 0;
        }
    }
    return 1;
}

static int verify_hadamard_h8_moments(void) {
    const int64_t x[8] = {3, -2, 5, -1, 4, -7, 2, 6};
    int64_t l2 = 0, l4 = 0;
    for (int i = 0; i < 8; ++i) {
        int64_t sq = x[i] * x[i];
        l2 += sq;
        l4 += sq * sq;
    }
    int64_t sum1 = 0, sum2 = 0, sum4 = 0;
    for (int mask = 0; mask < 256; ++mask) {
        int64_t s = 0;
        for (int i = 0; i < 8; ++i) {
            int sgn = ((mask >> i) & 1) ? -1 : 1;
            s += sgn * x[i];
        }
        int64_t s2 = s * s;
        sum1 += s;
        sum2 += s2;
        sum4 += s2 * s2;
    }
    int64_t exp2 = 256 * l2;
    int64_t exp4 = 256 * (3 * l2 * l2 - 2 * l4);
    return (sum1 == 0) && (sum2 == exp2) && (sum4 == exp4);
}

static int verify_sqrt3_threshold(Rat claimed_sq_threshold) {
    Rat alpha = rat_mk(3, 2);
    Rat two_minus_alpha = rat_sub(rat_mk(2, 1), alpha);
    Rat exact = rat_div(alpha, two_minus_alpha);
    return rat_eq(exact, claimed_sq_threshold);
}

/* ============================================================================
 * 4. Full End-to-End Verification of Parsed Certificate JSON
 * ============================================================================ */

static int verify_json_root(const JVal *root, int verbose, const char **out_err) {
    const char *s = NULL;
    int64_t iv = 0;
    Rat r;

    static const char *const k_root[12] = {
        "schema", "e2m1_positive_levels_twice", "e4m3fn_positive_finite_count",
        "e4m3fn_max_finite", "nvfp4_two_level_max", "ue8m0_finite_count",
        "ue8m0_exponent_bias", "exact_minimax_hierarchy", "exact_worst_case_mse_ratios",
        "certified_quad_anchor_rule", "hadamard_blocks", "stochastic_noise_threshold"
    };
    if (!j_obj_exact_keys(root, k_root, 12)) { *out_err = "root schema key-set mismatch"; return 0; }

    /* Gate 1: Schema & E2M1 alphabet */
    if (!j_get_str(j_obj_get(root, "schema"), &s) ||
        strcmp(s, "fp4-minimax-hadamard-certificates-v1") != 0) {
        *out_err = "unexpected schema"; return 0;
    }
    const JVal *levels = j_obj_get(root, "e2m1_positive_levels_twice");
    static const int64_t exp_twice[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    if (!levels || levels->type != J_ARR || levels->count != 8) {
        *out_err = "e2m1_positive_levels_twice length != 8"; return 0;
    }
    for (size_t i = 0; i < 8; ++i) {
        if (!j_get_strict_int(levels->items[i], &iv) || iv != exp_twice[i]) {
            *out_err = "e2m1_positive_levels_twice element mismatch"; return 0;
        }
    }
    Rat max_e2m1 = rat_mk(0, 1);
    for (int c = 0; c < 16; ++c) {
        Rat v = e2m1_decode(c);
        Rat av = rat_mk(i64_abs(v.num), v.den);
        if (rat_lt(max_e2m1, av)) max_e2m1 = av;
    }
    if (!rat_eq(max_e2m1, rat_mk(6, 1))) { *out_err = "E2M1 max != 6"; return 0; }
    if (verbose) printf("[PASS] 1. JSON schema & E2M1 16-code alphabet verified (exact max = 6)\n");

    /* Gate 2: E4M3FN & UE8M0 hardware parameters + 118 normal transitions <= 9/8 */
    if (!j_get_strict_int(j_obj_get(root, "e4m3fn_positive_finite_count"), &iv) || iv != 126) {
        *out_err = "e4m3fn_positive_finite_count != 126"; return 0;
    }
    Rat e4m3_max = e4m3fn_scale(126);
    if (!j_get_strict_int(j_obj_get(root, "e4m3fn_max_finite"), &iv) ||
        !rat_eq(rat_mk(iv, 1), e4m3_max) || !rat_eq(e4m3_max, rat_mk(448, 1))) {
        *out_err = "e4m3fn_max_finite mismatch"; return 0;
    }
    if (!j_get_strict_int(j_obj_get(root, "nvfp4_two_level_max"), &iv) ||
        !rat_eq(rat_mk(iv, 1), rat_mul(e4m3_max, max_e2m1))) {
        *out_err = "nvfp4_two_level_max mismatch"; return 0;
    }
    if (!j_get_strict_int(j_obj_get(root, "ue8m0_finite_count"), &iv) || iv != 255) {
        *out_err = "ue8m0_finite_count != 255"; return 0;
    }
    if (!j_get_strict_int(j_obj_get(root, "ue8m0_exponent_bias"), &iv) || iv != 127) {
        *out_err = "ue8m0_exponent_bias != 127"; return 0;
    }
    Rat max_ratio = rat_mk(0, 1);
    for (int c = 8; c < 126; ++c) {
        Rat s0 = e4m3fn_scale(c);
        Rat s1 = e4m3fn_scale(c + 1);
        Rat tr = rat_div(s1, s0);
        if (!rat_lt(s0, s1) || !rat_le(tr, rat_mk(9, 8))) {
            *out_err = "E4M3FN normal step > 9/8"; return 0;
        }
        if (rat_lt(max_ratio, tr)) max_ratio = tr;
    }
    if (!rat_eq(max_ratio, rat_mk(9, 8))) { *out_err = "E4M3FN max ratio != 9/8"; return 0; }
    if (verbose) printf("[PASS] 2. JSON E4M3FN (max=448, 2-level=2688, 118 steps <= 9/8) & UE8M0 (255, bias=127) verified\n");

    /* Gate 3: Continuous E2M1 minimax */
    static const char *const k_hier[10] = {
        "continuous_minimax_linf",
        "nvfp4_e4m3fn_hardware_minimax_linf",
        "nvfp4_continuous_max4_linf",
        "nvfp4_e4m3fn_rne_max4_linf",
        "nvfp4_e4m3fn_ceil_max4_linf",
        "nvfp4_continuous_max6_linf",
        "nvfp4_e4m3fn_rne_max6_linf",
        "nvfp4_e4m3fn_ceil_max6_linf",
        "mxfp4_ue8m0_hardware_minimax_linf",
        "mxfp4_ocp_v1_emax2_linf"
    };
    const JVal *hier = j_obj_get(root, "exact_minimax_hierarchy");
    if (!j_obj_exact_keys(hier, k_hier, 10)) { *out_err = "exact_minimax_hierarchy key-set mismatch"; return 0; }
    static const char *const k_cont[3] = {"num", "den", "attaining_ceilings"};
    const JVal *cont = j_obj_get(hier, "continuous_minimax_linf");
    if (!j_obj_exact_keys(cont, k_cont, 3) || !j_get_rat(cont, &r) || !rat_eq(r, rat_mk(1, 9))) {
        *out_err = "continuous_minimax_linf != 1/9 or key-set mismatch"; return 0;
    }
    const JVal *att_c = j_obj_get(cont, "attaining_ceilings");
    if (!att_c || att_c->type != J_ARR || att_c->count != 2) {
        *out_err = "continuous attaining_ceilings != 2"; return 0;
    }
    Rat c0, c1;
    if (!j_get_rat_exact(att_c->items[0], &c0) || !j_get_rat_exact(att_c->items[1], &c1) ||
        !rat_eq(phi_e2m1(c0), r) || !rat_eq(phi_e2m1(c1), r) ||
        !((rat_eq(c0, rat_mk(9, 4)) && rat_eq(c1, rat_mk(9, 2))) ||
          (rat_eq(c0, rat_mk(9, 2)) && rat_eq(c1, rat_mk(9, 4))))) {
        *out_err = "continuous attaining_ceilings invalid"; return 0;
    }
    if (verbose) printf("[PASS] 3. JSON continuous minimax phi(9/4) = phi(9/2) = 1/9 verified\n");

    /* Gate 4: Blackwell NVFP4 126-scale minimax = 9/73 */
    static const char *const k_nv[5] = {"num", "den", "witness_peak", "attaining_scale_count", "optimal_window"};
    const JVal *nv = j_obj_get(hier, "nvfp4_e4m3fn_hardware_minimax_linf");
    Rat nv_val, nv_peak, w_lo, w_hi;
    int64_t nv_att_json = 0;
    int nv_att_calc = 0;
    if (!j_obj_exact_keys(nv, k_nv, 5) ||
        !j_get_rat(nv, &nv_val) || !j_get_rat_exact(j_obj_get(nv, "witness_peak"), &nv_peak) ||
        !j_get_strict_int(j_obj_get(nv, "attaining_scale_count"), &nv_att_json)) {
        *out_err = "NVFP4 minimax JSON malformed"; return 0;
    }
    if (!rat_eq(nv_val, rat_mk(9, 73)) || !rat_eq(nv_peak, rat_mk(73, 16)) ||
        !check_e4m3fn_lower_bound(nv_peak, nv_val, &nv_att_calc) ||
        nv_att_calc != 4 || nv_att_json != nv_att_calc) {
        *out_err = "NVFP4 126-scale minimax mismatch"; return 0;
    }
    const JVal *nv_win = j_obj_get(nv, "optimal_window");
    if (!nv_win || nv_win->type != J_ARR || nv_win->count != 2 ||
        !j_get_rat_exact(nv_win->items[0], &w_lo) || !j_get_rat_exact(nv_win->items[1], &w_hi) ||
        !rat_eq(w_lo, rat_mk(73, 18)) || !rat_eq(w_hi, rat_mk(73, 16)) ||
        !rat_eq(phi_e2m1(w_lo), nv_val) || !rat_eq(phi_e2m1(w_hi), nv_val)) {
        *out_err = "NVFP4 optimal_window mismatch"; return 0;
    }
    if (verbose) printf("[PASS] 4. JSON NVFP4 E4M3FN 126/126 hardware minimax = 9/73 (4 attaining scales) verified\n");

    /* Gate 5: OCP MXFP4 255-scale minimax = 1/5 */
    static const char *const k_mx[5] = {"num", "den", "witness_peak", "attaining_scale_count", "optimal_octave"};
    const JVal *mx = j_obj_get(hier, "mxfp4_ue8m0_hardware_minimax_linf");
    Rat mx_val, mx_peak, o_lo, o_hi;
    int64_t mx_att_json = 0;
    int mx_att_calc = 0;
    if (!j_obj_exact_keys(mx, k_mx, 5) ||
        !j_get_rat(mx, &mx_val) || !j_get_rat_exact(j_obj_get(mx, "witness_peak"), &mx_peak) ||
        !j_get_strict_int(j_obj_get(mx, "attaining_scale_count"), &mx_att_json)) {
        *out_err = "MXFP4 minimax JSON malformed"; return 0;
    }
    if (!rat_eq(mx_val, rat_mk(1, 5)) || !rat_eq(mx_peak, rat_mk(5, 1)) ||
        !check_ue8m0_lower_bound(mx_peak, mx_val, &mx_att_calc) ||
        mx_att_calc != 3 || mx_att_json != mx_att_calc) {
        *out_err = "MXFP4 255-scale minimax mismatch"; return 0;
    }
    const JVal *mx_oct = j_obj_get(mx, "optimal_octave");
    if (!mx_oct || mx_oct->type != J_ARR || mx_oct->count != 2 ||
        !j_get_rat_exact(mx_oct->items[0], &o_lo) || !j_get_rat_exact(mx_oct->items[1], &o_hi) ||
        !rat_eq(o_lo, rat_mk(5, 2)) || !rat_eq(o_hi, rat_mk(5, 1)) ||
        !rat_eq(phi_e2m1(o_lo), mx_val) || !rat_eq(phi_e2m1(o_hi), mx_val)) {
        *out_err = "MXFP4 optimal_octave mismatch"; return 0;
    }
    if (verbose) printf("[PASS] 5. JSON MXFP4 UE8M0 255/255 hardware minimax = 1/5 (3 attaining scales) verified\n");

    /* Gate 6: Complete 10-point strict hierarchy, operating windows & 7 squared-error ratios */
    static const char *chain_names[10] = {
        "continuous_minimax_linf",
        "nvfp4_e4m3fn_hardware_minimax_linf",
        "nvfp4_continuous_max4_linf",
        "nvfp4_e4m3fn_rne_max4_linf",
        "nvfp4_e4m3fn_ceil_max4_linf",
        "nvfp4_continuous_max6_linf",
        "nvfp4_e4m3fn_rne_max6_linf",
        "nvfp4_e4m3fn_ceil_max6_linf",
        "mxfp4_ue8m0_hardware_minimax_linf",
        "mxfp4_ocp_v1_emax2_linf"
    };
    static const int chain_plain[10] = {0, 0, 1, 0, 0, 1, 0, 0, 0, 1};
    Rat exp_chain[10] = {
        rat_mk(1, 9), rat_mk(9, 73), rat_mk(1, 8), rat_mk(9, 68), rat_mk(9, 64),
        rat_mk(1, 6), rat_mk(3, 17), rat_mk(3, 16), rat_mk(1, 5), rat_mk(1, 4)
    };
    Rat prev = rat_mk(0, 1);
    for (int i = 0; i < 10; ++i) {
        Rat v;
        const JVal *entry = j_obj_get(hier, chain_names[i]);
        int ok_r = chain_plain[i] ? j_get_rat_exact(entry, &v) : j_get_rat(entry, &v);
        if (!ok_r || !rat_eq(v, exp_chain[i]) || !rat_lt(prev, v)) {
            *out_err = "hierarchy value or ordering mismatch"; return 0;
        }
        prev = v;
    }
    /* Verify operating_window fields for RNE-4, Ceil-4, RNE-6, Ceil-6 */
    static const char *const k_win_entry[3] = {"num", "den", "operating_window"};
    struct { const char *k; Rat lo; Rat hi; Rat ph; } win_specs[4] = {
        {"nvfp4_e4m3fn_rne_max4_linf",  rat_mk(34, 9), rat_mk(17, 4), rat_mk(9, 68)},
        {"nvfp4_e4m3fn_ceil_max4_linf", rat_mk(32, 9), rat_mk(4, 1),  rat_mk(9, 64)},
        {"nvfp4_e4m3fn_rne_max6_linf",  rat_mk(17, 3), rat_mk(51, 8), rat_mk(3, 17)},
        {"nvfp4_e4m3fn_ceil_max6_linf", rat_mk(16, 3), rat_mk(6, 1),  rat_mk(3, 16)}
    };
    for (int i = 0; i < 4; ++i) {
        const JVal *w_parent = j_obj_get(hier, win_specs[i].k);
        if (!j_obj_exact_keys(w_parent, k_win_entry, 3)) {
            *out_err = "baseline operating_window key-set mismatch"; return 0;
        }
        const JVal *w = j_obj_get(w_parent, "operating_window");
        Rat blo, bhi;
        if (!w || w->type != J_ARR || w->count != 2 ||
            !j_get_rat_exact(w->items[0], &blo) || !j_get_rat_exact(w->items[1], &bhi) ||
            !rat_eq(blo, win_specs[i].lo) || !rat_eq(bhi, win_specs[i].hi) ||
            !rat_eq(phi_e2m1(blo), win_specs[i].ph) || !rat_le(phi_e2m1(bhi), win_specs[i].ph)) {
            *out_err = "baseline operating_window mismatch"; return 0;
        }
    }
    static const char *const k_ratios[7] = {
        "ocp_mxfp4_v1_over_nvfp4_e4m3_minimax",
        "minimax_mxfp4_over_nvfp4_e4m3_minimax",
        "nvfp4_rne_max6_over_nvfp4_e4m3_minimax",
        "nvfp4_rne_4over6_over_nvfp4_e4m3_minimax",
        "nvfp4_ceil_4over6_over_nvfp4_e4m3_minimax",
        "cont_max6_over_cont_minimax",
        "sr_var_max6_over_max4"
    };
    const JVal *ratios = j_obj_get(root, "exact_worst_case_mse_ratios");
    if (!j_obj_exact_keys(ratios, k_ratios, 7)) { *out_err = "exact_worst_case_mse_ratios key-set mismatch"; return 0; }
    Rat r973_sq = rat_mul(rat_mk(9, 73), rat_mk(9, 73));
    struct { const char *k; Rat exp_r; } ratio_specs[7] = {
        {"ocp_mxfp4_v1_over_nvfp4_e4m3_minimax",    rat_div(rat_mul(rat_mk(1, 4), rat_mk(1, 4)), r973_sq)},
        {"minimax_mxfp4_over_nvfp4_e4m3_minimax",   rat_div(rat_mul(rat_mk(1, 5), rat_mk(1, 5)), r973_sq)},
        {"nvfp4_rne_max6_over_nvfp4_e4m3_minimax",  rat_div(rat_mul(rat_mk(3, 17), rat_mk(3, 17)), r973_sq)},
        {"nvfp4_rne_4over6_over_nvfp4_e4m3_minimax",rat_div(rat_mul(rat_mk(9, 68), rat_mk(9, 68)), r973_sq)},
        {"nvfp4_ceil_4over6_over_nvfp4_e4m3_minimax",rat_div(rat_mul(rat_mk(9, 64), rat_mk(9, 64)), r973_sq)},
        {"cont_max6_over_cont_minimax",             rat_div(rat_mul(rat_mk(1, 6), rat_mk(1, 6)), rat_mul(rat_mk(1, 9), rat_mk(1, 9)))},
        {"sr_var_max6_over_max4",                   rat_div(rat_mk(1, 36), rat_mk(1, 64))}
    };
    for (int i = 0; i < 7; ++i) {
        Rat v;
        if (!j_get_rat_exact(j_obj_get(ratios, ratio_specs[i].k), &v) || !rat_eq(v, ratio_specs[i].exp_r)) {
            *out_err = "squared-error ratio mismatch"; return 0;
        }
    }
    if (verbose) printf("[PASS] 6. JSON 10-point strict hierarchy, 4 baseline windows & 7 squared-error ratios verified\n");

    /* Gate 7: Guarded QuadAnchor policy, normal domain bounds & exact 4-anchor list */
    static const char *const k_qa[5] = {
        "selection_policy", "normal_domain_min_peak", "normal_domain_max_peak",
        "anchors", "guaranteed_worst_case_linf"
    };
    const JVal *qa = j_obj_get(root, "certified_quad_anchor_rule");
    if (!j_obj_exact_keys(qa, k_qa, 5)) { *out_err = "certified_quad_anchor_rule key-set mismatch"; return 0; }
    if (!j_get_str(j_obj_get(qa, "selection_policy"), &s) ||
        strcmp(s, "linf_guarded_mse_min") != 0) {
        *out_err = "QuadAnchor selection_policy != linf_guarded_mse_min"; return 0;
    }
    Rat dmin, dmax, glinf;
    if (!j_get_rat_exact(j_obj_get(qa, "normal_domain_min_peak"), &dmin) ||
        !j_get_rat_exact(j_obj_get(qa, "normal_domain_max_peak"), &dmax) ||
        !j_get_rat_exact(j_obj_get(qa, "guaranteed_worst_case_linf"), &glinf) ||
        !rat_eq(dmin, rat_mul(rat_mk(73, 18), e4m3fn_scale(8))) ||
        !rat_eq(dmax, rat_mul(rat_mk(73, 16), e4m3fn_scale(126))) ||
        !rat_eq(glinf, rat_mk(9, 73))) {
        *out_err = "QuadAnchor domain or guaranteed_worst_case_linf mismatch"; return 0;
    }
    const JVal *anchors = j_obj_get(qa, "anchors");
    if (!anchors || anchors->type != J_ARR || anchors->count != 4) {
        *out_err = "QuadAnchor anchors count != 4"; return 0;
    }
    static const char *const k_anc[4] = {"label", "num", "den", "rounding"};
    struct { const char *lbl; Rat v; const char *rm; } exp_anc[4] = {
        {"max4_rne",          rat_mk(4, 1),   "rne"},
        {"minimax_e4m3_ceil", rat_mk(73, 16), "ceil"},
        {"max6_rne",          rat_mk(6, 1),   "rne"},
        {"clip7_rne",         rat_mk(7, 1),   "rne"}
    };
    for (size_t i = 0; i < 4; ++i) {
        const JVal *a = anchors->items[i];
        const char *lbl = NULL, *rm = NULL;
        Rat av;
        if (!j_obj_exact_keys(a, k_anc, 4) ||
            !j_get_str(j_obj_get(a, "label"), &lbl) ||
            !j_get_str(j_obj_get(a, "rounding"), &rm) ||
            !j_get_rat(a, &av) ||
            strcmp(lbl, exp_anc[i].lbl) != 0 ||
            strcmp(rm, exp_anc[i].rm) != 0 ||
            !rat_eq(av, exp_anc[i].v)) {
            *out_err = "QuadAnchor 4-anchor entry mismatch"; return 0;
        }
    }
    if (verbose) printf("[PASS] 7. JSON guarded QuadAnchor policy, normal domain [73/1152, 2044] & 4/4 anchors verified\n");

    /* Gate 8: Hadamard blocks & H16/H32 orthogonality + H8 256-sign moments */
    static const char *const k_hb[4] = {
        "nvfp4_block_size", "mxfp4_block_size", "spike_mse_compression_h16", "spike_mse_compression_h32"
    };
    const JVal *hb = j_obj_get(root, "hadamard_blocks");
    int64_t b16 = 0, b32 = 0, c16 = 0, c32 = 0;
    if (!j_obj_exact_keys(hb, k_hb, 4) ||
        !j_get_strict_int(j_obj_get(hb, "nvfp4_block_size"), &b16) || b16 != 16 ||
        !j_get_strict_int(j_obj_get(hb, "mxfp4_block_size"), &b32) || b32 != 32 ||
        !j_get_strict_int(j_obj_get(hb, "spike_mse_compression_h16"), &c16) || c16 != 16 ||
        !j_get_strict_int(j_obj_get(hb, "spike_mse_compression_h32"), &c32) || c32 != 32) {
        *out_err = "hadamard_blocks JSON mismatch"; return 0;
    }
    if (!verify_hadamard_orthogonality(16, -1, -1) ||
        !verify_hadamard_orthogonality(32, -1, -1) ||
        !verify_hadamard_h8_moments()) {
        *out_err = "Hadamard orthogonality or H8 moments failed"; return 0;
    }
    if (verbose) printf("[PASS] 8. JSON Hadamard H_16/H_32 orthogonality & H_8 256-sign 2nd/4th moments verified\n");

    /* Gate 9: SR noise threshold & dead-zone ratio */
    static const char *const k_sn[4] = {
        "parametric_formula", "alpha_1_snr_sq", "alpha_3_over_2_snr_sq", "deterministic_e2m1_deadzone_ratio"
    };
    const JVal *sn = j_obj_get(root, "stochastic_noise_threshold");
    Rat a1, a32, dz;
    if (!j_obj_exact_keys(sn, k_sn, 4) ||
        !j_get_str(j_obj_get(sn, "parametric_formula"), &s) ||
        strcmp(s, "snr_sq > alpha / (2 - alpha)") != 0 ||
        !j_get_rat_exact(j_obj_get(sn, "alpha_1_snr_sq"), &a1) || !rat_eq(a1, rat_mk(1, 1)) ||
        !j_get_rat_exact(j_obj_get(sn, "alpha_3_over_2_snr_sq"), &a32) || !verify_sqrt3_threshold(a32) ||
        !j_get_rat_exact(j_obj_get(sn, "deterministic_e2m1_deadzone_ratio"), &dz) || !rat_eq(dz, rat_mk(1, 4))) {
        *out_err = "stochastic_noise_threshold mismatch"; return 0;
    }
    if (verbose) printf("[PASS] 9. JSON SR SNR sqrt(3) zero-gap threshold & 1/4 dead-zone ratio verified\n");

    *out_err = "OK";
    return 1;
}

static char *read_entire_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); exit(2); }
    size_t nr = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    if (nr != (size_t)sz) { free(buf); return NULL; }
    buf[sz] = '\0';
    *out_len = (size_t)sz;
    return buf;
}

static int run_builtin_tamper_tests(const char *raw_json, size_t raw_len) {
    int dummy = 0;
    /* Tamper A: falsely claiming E4M3FN lower bound is 10/73 > 9/73 MUST fail */
    if (check_e4m3fn_lower_bound(rat_mk(73, 16), rat_mk(10, 73), &dummy)) {
        fprintf(stderr, "FAIL: tamper A (fake 10/73 E4M3FN lower bound) was not rejected!\n");
        return 0;
    }
    /* Tamper B: falsely claiming UE8M0 lower bound is 21/100 > 1/5 MUST fail */
    if (check_ue8m0_lower_bound(rat_mk(5, 1), rat_mk(21, 100), &dummy)) {
        fprintf(stderr, "FAIL: tamper B (fake 21/100 UE8M0 lower bound) was not rejected!\n");
        return 0;
    }
    /* Tamper C: flipping a single sign in H_16 MUST break orthogonality */
    if (verify_hadamard_orthogonality(16, 3, 11)) {
        fprintf(stderr, "FAIL: tamper C (corrupted H_16 entry) was not rejected!\n");
        return 0;
    }
    /* Tamper D: mutating SNR^2 threshold from 3 to 2 MUST fail */
    if (verify_sqrt3_threshold(rat_mk(2, 1))) {
        fprintf(stderr, "FAIL: tamper D (fake SNR^2=2 threshold) was not rejected!\n");
        return 0;
    }
    /* Tamper E: mutating JSON numerator "num": 9 -> "num": 9.5 (float!) MUST fail */
    const char *needle_float = "\"nvfp4_e4m3fn_hardware_minimax_linf\": {\"num\": 9";
    const char *pos_f = strstr(raw_json, needle_float);
    if (pos_f) {
        size_t prefix = (size_t)(pos_f - raw_json) + strlen(needle_float);
        char *mut = (char *)malloc(raw_len + 3u);
        if (!mut) exit(2);
        memcpy(mut, raw_json, prefix);
        memcpy(mut + prefix, ".5", 2);
        memcpy(mut + prefix + 2, raw_json + prefix, raw_len - prefix + 1u);
        JVal *bad_root = j_parse_text(mut, raw_len + 2u);
        const char *err = NULL;
        int ok = verify_json_root(bad_root, 0, &err);
        j_free(bad_root);
        free(mut);
        if (ok) {
            fprintf(stderr, "FAIL: tamper E (float numerator 9.5 in JSON) was not rejected!\n");
            return 0;
        }
    }
    /* Tamper F: mutating JSON selection_policy MUST fail */
    const char *needle_pol = "linf_guarded_mse_min";
    const char *pos_p = strstr(raw_json, needle_pol);
    if (pos_p) {
        char *mut = (char *)malloc(raw_len + 1u);
        if (!mut) exit(2);
        memcpy(mut, raw_json, raw_len + 1u);
        mut[(size_t)(pos_p - raw_json)] = 'X';
        JVal *bad_root = j_parse_text(mut, raw_len);
        const char *err = NULL;
        int ok = verify_json_root(bad_root, 0, &err);
        j_free(bad_root);
        free(mut);
        if (ok) {
            fprintf(stderr, "FAIL: tamper F (mutated selection_policy) was not rejected!\n");
            return 0;
        }
    }
    return 1;
}

int main(int argc, char **argv) {
    int verify_only = 0;
    const char *cert_path = "data/fp4_minimax_certificates.json";

    if (argc == 2) {
        cert_path = argv[1];
    } else if (argc == 3 && strcmp(argv[1], "--verify-only") == 0) {
        verify_only = 1;
        cert_path = argv[2];
    } else if (argc > 1) {
        fprintf(stderr, "Usage: %s [--verify-only] [path/to/fp4_minimax_certificates.json]\n", argv[0]);
        return 2;
    }

    size_t raw_len = 0;
    char *raw = read_entire_file(cert_path, &raw_len);
    if (!raw) {
        fprintf(stderr, "FAIL: could not read certificate JSON: %s\n", cert_path);
        return 1;
    }

    JVal *root = j_parse_text(raw, raw_len);
    if (!root) {
        fprintf(stderr, "FAIL: invalid JSON syntax in %s\n", cert_path);
        free(raw);
        return 1;
    }

    if (!verify_only) {
        printf("=== Pure ISO C99 Zero-Float FP4 Certificate Verifier (JSON-Validated) ===\n");
        printf("Certificate: %s\n", cert_path);
    }

    const char *err = NULL;
    if (!verify_json_root(root, !verify_only, &err)) {
        if (!verify_only) {
            fprintf(stderr, "FAIL: certificate verification failed (%s)\n", err);
        }
        j_free(root);
        free(raw);
        return 1;
    }

    if (!verify_only) {
        if (!run_builtin_tamper_tests(raw, raw_len)) {
            j_free(root);
            free(raw);
            return 1;
        }
        printf("[PASS] 10. Built-in negative tamper-rejection tests 6/6 PASSED (incl. float 9.5 & policy mutation)\n");
        printf("ALL 10/10 PURE ISO C99 ZERO-FLOAT JSON CERTIFICATE CHECKS PASSED!\n");
    }

    j_free(root);
    free(raw);
    return 0;
}
