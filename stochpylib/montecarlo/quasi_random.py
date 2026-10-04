"""Quasi-random / low-discrepancy sequences — the foundation everything else here samples from.

All sequence classes share the same shape::

    seq = SobolSequence(dim=5, random_state=None)
    pts = seq.generate(n)   # -> ndarray of shape (n, dim), values in [0, 1)

Implemented natively (no scipy dependency at runtime):

- :class:`HaltonSequence` — radical inverse in per-dimension prime bases.
- :class:`FaureSequence` — base ``b >= dim``; dimension ``j`` applies the ``j``-th power of
  the Pascal matrix (mod ``b``) to the base-``b`` digits — the distinct powers are what make
  the coordinates mutually low-discrepancy.
- :class:`SobolSequence` — base-2 digital net from *primitive* polynomials over GF(2), with the
  Joe-Kuo direction numbers for up to 1111 dimensions.
- :class:`NiederreiterSequence` — the Niederreiter (1988) base-2 ``(t, s)``-sequence of
  Bratley-Fox-Niederreiter (1992): generator matrices from the Laurent expansions of
  ``x^k / p_i(x)^J`` over the first ``s`` irreducible polynomials (``t <= sum(deg p_i - 1)``).
- :class:`DigitalNetBase2` — general configurable GF(2) digital-net engine.
- :class:`LowDiscrepancy` — factory/facade picking a sequence by name.

Direction-number note: :class:`SobolSequence` expands the standard Joe-Kuo polynomials and initial
direction numbers (1111 dimensions, 30 columns; ``_direction_numbers.py`` stores only those compact data
and derives the matrix lazily) — identical to the data used by ``scipy.stats.qmc.Sobol``.
Consequences, verified in tests:

- Every ``generate_block(m)`` (the first ``2**m`` points including the origin) is an
  *exactly* balanced ``(t,m,s)``-net block: perfect half/quarter/eighth stratification.
- As a set, ``generate_block(m)`` equals scipy's block bitwise; enumeration order differs
  (natural order here, Gray-code order in scipy).
- Streaming mode still skips the origin point, so a plain ``generate(2**m)`` window is
  misaligned by one position and shows +-1 imbalance — use ``generate_block`` when exact
  balance matters.

Custom-polynomial nets and Sobol beyond dimension 1111 use the GF(2)-recurrence machinery with simple
canonical initial values (balance within +-1, documented). :meth:`DigitalNetBase2.t_value` computes the
exact quality parameter ``t`` of the first ``2**m`` points by GF(2) rank tests. Scrambling uses a seeded
digital shift (base 2), which preserves net structure, or an additive shift mod 1 (Halton/Faure).
"""

import numpy as np

from stochpylib.montecarlo import _direction_numbers as _dn
from stochpylib._rng import as_generator as _rng

__all__ = [
    "HaltonSequence",
    "FaureSequence",
    "SobolSequence",
    "NiederreiterSequence",
    "DigitalNetBase2",
    "LowDiscrepancy",
    "radical_inverse",
    "first_primes",
]

_BITS = 53  # stay inside float64 exact-integer range


def first_primes(count):
    """First ``count`` prime numbers."""
    primes = []
    candidate = 2
    while len(primes) < count:
        if all(candidate % p != 0 for p in primes if p * p <= candidate):
            primes.append(candidate)
        candidate += 1 if candidate == 2 else 2
    return primes


def radical_inverse(index, base):
    """van der Corput radical inverse of ``index`` in ``base``."""
    result = 0.0
    factor = 1.0 / base
    index = int(index)
    while index > 0:
        result += factor * (index % base)
        index //= base
        factor /= base
    return result


def _smallest_prime_geq(x):
    p = max(int(x), 2)
    while True:
        if all(p % d != 0 for d in range(2, int(p**0.5) + 1)):
            return p
        p += 1


def _to_digits_lsb(index, base):
    """Digits of ``index`` in ``base``, least-significant first."""
    digits = []
    while index > 0:
        digits.append(index % base)
        index //= base
    return digits


def _is_irreducible_gf2(degree, inner_bits):
    """Is ``x^degree + inner_bits-poly + 1`` irreducible? (trial division)."""
    poly = (1 << degree) | inner_bits | 1

    def divides(q):
        rem = poly
        while rem.bit_length() >= q.bit_length():
            rem ^= q << (rem.bit_length() - q.bit_length())
        return rem == 0

    if degree == 1:
        return True
    for d in range(1, degree // 2 + 1):
        for inner in range(1 << d):
            if divides((1 << d) | (inner << 1) | 1):
                return False
    return True


def _first_irreducible_polys(count):
    """First ``count`` irreducible polys over GF(2), by (degree, inner_bits)."""
    out = []
    degree = 1
    while len(out) < count:
        found = None
        for inner in range(1 << max(degree - 1, 0)):
            bits = 0 if degree == 1 else (inner << 1)
            if _is_irreducible_gf2(degree, bits):
                found = bits
                break
        if found is not None:
            out.append((degree, found))
        degree += 1
    return out


def _primitive_poly_per_degree(max_degree):
    """One *primitive* polynomial per degree 1..max_degree: list of (degree, inner_bits)."""
    out = []

    def multiplicative_order(poly, degree):
        # order of x modulo poly; == 2^degree - 1 iff primitive
        def mul(a, b):
            res = 0
            while b:
                if b & 1:
                    res ^= a
                b >>= 1
                a <<= 1
                if (a >> degree) & 1:
                    a ^= poly
            return res

        target = (1 << degree) - 1
        power = 2
        order = 1
        while power != 1 and order < target:
            power = mul(power, 2)
            order += 1
        return order == target

    degree = 1
    while degree <= max_degree:
        for inner in range(1 << max(degree - 1, 0)):
            bits = 0 if degree == 1 else (inner << 1)
            if multiplicative_order((1 << degree) | bits | 1, degree):
                out.append((degree, bits))
                break
        degree += 1
    return out


class _LowDiscrepancyBase:
    """Shared plumbing: dim validation, generate() contract."""

    def __init__(self, dim=1):
        dim = int(dim)
        if dim < 1:
            raise ValueError("dim must be >= 1")
        self.dim = dim

    def _raw(self, n):
        raise NotImplementedError

    def generate(self, n):
        """Return the next ``n`` points as an ``(n, dim)`` float array in [0, 1)."""
        n = int(n)
        if n < 0:
            raise ValueError("n must be >= 0")
        pts = np.asarray(self._raw(n), dtype=float).reshape(n, self.dim)
        return np.clip(pts, 0.0, 1.0 - 1e-15)


class HaltonSequence(_LowDiscrepancyBase):
    """Halton sequence: radical inverse in the first ``dim`` prime bases."""

    def __init__(self, dim=1, random_state=None):
        super().__init__(dim)
        self.bases = first_primes(dim)
        # additive shift mod 1 (seeded -> reproducible); unshifted when no seed given
        self._shifts = (
            _rng(random_state).uniform(size=dim) if random_state is not None else None
        )

    def _raw(self, n):
        cols = [[radical_inverse(i, b) for i in range(1, n + 1)] for b in self.bases]
        pts = np.array(cols, dtype=float).T
        if self._shifts is not None:
            pts = (pts + self._shifts) % 1.0
        return pts


class FaureSequence(_LowDiscrepancyBase):
    """Faure sequence: base ``b`` = smallest prime >= dim; coordinate ``j`` applies
    ``Pascal^j mod b`` to the base-b digits so all pairs of coordinates are balanced."""

    def __init__(self, dim=1, random_state=None):
        super().__init__(dim)
        self.base = _smallest_prime_geq(dim)
        self._shifts = (
            _rng(random_state).uniform(size=dim) if random_state is not None else None
        )
        b = self.base
        size = max(dim, 16)
        pascal = np.zeros((size, size), dtype=np.int64)
        from math import comb

        for i in range(size):
            for j in range(i, size):
                pascal[i, j] = comb(j, i) % b
        self._mats = [np.eye(size, dtype=np.int64)]
        for _ in range(1, dim):
            nxt = (self._mats[-1] @ pascal) % b
            self._mats.append(nxt)

    def _point(self, index, coord):
        b = self.base
        digits = _to_digits_lsb(index, b)
        mat = self._mats[coord]
        m = len(digits)
        vec = np.array(digits, dtype=np.int64)
        transformed = (mat[:m, :m] @ vec) % b
        value = 0.0
        factor = 1.0 / b
        for dig in transformed:
            value += factor * float(dig)
            factor /= b
        return value

    def _raw(self, n):
        pts = np.empty((n, self.dim), dtype=float)
        for coord in range(self.dim):
            pts[:, coord] = [self._point(i, coord) for i in range(1, n + 1)]
        if self._shifts is not None:
            pts = (pts + self._shifts) % 1.0
        return pts


class DigitalNetBase2(_LowDiscrepancyBase):
    """General base-2 digital net.

    Two operating modes:

    - **Standard table** (default for :class:`SobolSequence` with ``dim <= 1111``): uses the
      Joe-Kuo direction numbers (:mod:`stochpylib.montecarlo._direction_numbers`, 30 columns). With these, every ``generate_block(m)`` is an *exactly* balanced
      ``(t,m,s)``-net block and the points match ``scipy.stats.qmc.Sobol`` as a set.
    - **GF(2) machinery**: generator polynomials + direction-number recurrence (53 columns);
      used by :class:`NiederreiterSequence`, custom ``polys``, or dims beyond the table
      (balance then documented within +-1).

    Points advance in natural order: ``x_i = XOR of V[:, b] over the set bits b of i``
    (i = 1, 2, 3, ...; the origin point i = 0 is skipped in streaming mode).
    """

    BITS = _BITS

    def __init__(self, dim=1, polys=None, random_state=None, init="canonical",
                 direction_matrix=None):
        super().__init__(dim)
        self.init = init
        if direction_matrix is not None:
            self.BITS = int(direction_matrix.shape[1])
            self._V = np.asarray(direction_matrix, dtype=np.int64)
            self.polys = None
            self.uses_standard_table = True
        elif polys is None and dim <= _dn.MAX_TABLE_DIM:
            self.BITS = _dn.TABLE_WIDTH
            self._V = _dn.direction_matrix(dim)
            self.polys = None
            self.uses_standard_table = True
        else:
            if polys is None:
                polys = _primitive_poly_per_degree(dim)
            if len(polys) < dim:
                raise ValueError(f"need {dim} generator polynomials, got {len(polys)}")
            self.polys = [(int(d), int(b)) for d, b in polys[:dim]]
            self.BITS = 53
            self._V = self._build_direction_numbers()
            self.uses_standard_table = False
        rng = _rng(random_state) if random_state is not None else None
        self._shift_mask = (
            rng.integers(0, 1 << self.BITS, size=self.dim, dtype=np.int64)
            if rng is not None
            else None
        )
        self.reset()

    def _build_direction_numbers(self):
        V = np.zeros((self.dim, self.BITS), dtype=np.int64)
        for row, (degree, inner_bits) in enumerate(self.polys):
            # Dimension 1 is exactly van der Corput: m_j = 1 at every level; the generic recurrence
            # on x+1 would double even integers and corrupt the net.
            if row == 0:
                V[row, :] = np.left_shift(1, self.BITS - 1 - np.arange(self.BITS))
                continue
            for j in range(1, degree + 1):
                if self.init == "ones":
                    m = 1
                elif self.init == "canonical":
                    m = 2 * j - 1
                else:
                    raise ValueError(f"unknown init {self.init!r}")
                V[row, j - 1] = m << (self.BITS - j)
            # recurrence for j > degree (Bratley-Fox / Antonov-Saleev form):
            #   v_j = v_{j-degree} ^ (v_{j-degree} >> degree) ^ XOR_{a_k=1} v_{j-k}
            for j in range(degree + 1, self.BITS + 1):
                newv = V[row, j - degree - 1] ^ (V[row, j - degree - 1] >> degree)
                for k in range(1, degree):
                    if (inner_bits >> (degree - 1 - k)) & 1:
                        newv ^= V[row, j - k - 1]
                V[row, j - 1] = newv
        return V

    def reset(self):
        """Restart the stream at the beginning."""
        self._index = 0

    def _points_for_indices(self, idx):
        acc = np.zeros((len(idx), self.dim), dtype=np.int64)
        for b in range(self.BITS):
            sel = ((idx >> b) & 1).astype(bool)
            if sel.any():
                acc[sel] ^= self._V[:, b]
        out = acc.astype(float) / float(1 << self.BITS)
        if self._shift_mask is not None:  # seeded digital shift preserves net structure
            ints = (out * (1 << self.BITS)).astype(np.int64)
            out = (ints ^ self._shift_mask) / float(1 << self.BITS)
        return out

    def t_value(self, m):
        """Exact quality parameter ``t`` of the first ``2**m`` points as a ``(t, m, s)``-net: ``m``
        minus the largest ``k`` such that, for every way ``d_1 + ... + d_s = k``, the first ``d_i``
        rows of the ``i``-th generator matrix (truncated to ``m`` columns) are linearly independent
        over GF(2). ``m`` up to about 14 for ``s <= 8`` is cheap (rank tests of ``<= m`` bit-rows)."""
        m = int(m)
        if not (0 < m <= self.BITS):
            raise ValueError(f"m must be in 1..{self.BITS}")
        rows = []
        for i in range(self.dim):
            rows.append([sum(((int(self._V[i, r]) >> (self.BITS - j)) & 1) << r for r in range(m))
                         for j in range(1, m + 1)])

        def compositions(total, parts):
            if parts == 1:
                yield (total,)
                return
            for first in range(total + 1):
                for rest in compositions(total - first, parts - 1):
                    yield (first,) + rest

        def independent(vectors):
            basis = []
            for v in vectors:
                for b in basis:
                    v = min(v, v ^ b)
                if v == 0:
                    return False
                basis.append(v)
            return True

        for k in range(m, -1, -1):
            if all(independent([row for i, d in enumerate(comp) for row in rows[i][:d]])
                   for comp in compositions(k, self.dim)):
                return m - k
        return m

    def generate_block(self, m):
        """Return exactly the first ``2**m`` points INCLUDING the origin (stream indices
        ``0 .. 2**m - 1``) — the aligned block for which the net's balance is certified
        exact when the standard table is used. Does not disturb the stream position.
        """
        m = int(m)
        if not (0 < m <= self.BITS):
            raise ValueError(f"m must be in 1..{self.BITS}")
        return self._points_for_indices(np.arange(0, 1 << m, dtype=np.int64))

    def _raw(self, n):
        idx = np.arange(self._index + 1, self._index + n + 1, dtype=np.int64)
        out = self._points_for_indices(idx)
        self._index += n
        return out


def _sobol_polys(dim):
    return _primitive_poly_per_degree(dim)


def _niederreiter_polys(dim):
    return _first_irreducible_polys(dim)


def _gf2_clmul(a, b, mask):
    """Carry-less (GF(2)) product of two bit-packed polynomials, truncated by ``mask``."""
    res = 0
    while b:
        if b & 1:
            res ^= a
        a = (a << 1) & mask
        b >>= 1
    return res & mask


def _gf2_irreducible_polys_by_value(count):
    """First ``count`` irreducible polynomials over GF(2) as integers (bit ``t`` = coefficient of
    ``x^t``) in increasing numeric order: x, x+1, x^2+x+1, x^3+x+1, x^3+x^2+1, ..."""
    def reduces(poly):
        deg = poly.bit_length() - 1
        for q in range(2, 1 << (deg // 2 + 1)):
            if q.bit_length() - 1 < 1:
                continue
            rem = poly
            while rem.bit_length() >= q.bit_length():
                rem ^= q << (rem.bit_length() - q.bit_length())
            if rem == 0:
                return True
        return False

    out, poly = [], 2
    while len(out) < count:
        if poly in (2, 3) or not reduces(poly):
            out.append(poly)
        poly += 1
    return out


def _niederreiter_direction_matrix(dim, bits):
    """Direction integers of Niederreiter's (1988) sequence (Bratley, Fox & Niederreiter 1992).

    Dimension ``i`` uses the ``i``-th irreducible polynomial ``p`` of degree ``e``. Row ``j`` and column
    ``r`` of its generator matrix are ``c_jr = a(Q + 1, k, r)`` where ``j - 1 = Q e + k`` (``0 <= k < e``)
    and ``x^k / p(x)^(Q+1) = sum_r a(Q+1, k, r) x^(-r)`` is the Laurent expansion over GF(2) in ``1/x``.
    With ``z = 1/x`` the series is ``z^(J e - k) / p*(z)^J`` for the reciprocal polynomial ``p*``.
    """
    V = np.zeros((dim, bits), dtype=np.int64)
    mask = (1 << (bits + 2)) - 1
    for i, poly in enumerate(_gf2_irreducible_polys_by_value(dim)):
        e = poly.bit_length() - 1
        recip = int(format(poly, f"0{e + 1}b")[::-1], 2)
        inv = 0
        coeff = [1]
        for t in range(1, bits + 2):
            bit = 0
            for sft in range(1, min(t, e) + 1):
                if (recip >> sft) & 1:
                    bit ^= coeff[t - sft]
            coeff.append(bit)
        for t, bit in enumerate(coeff):
            inv |= bit << t
        powers = {1: inv}
        for j in range(1, bits + 1):
            q, k = divmod(j - 1, e)
            J = q + 1
            if J not in powers:
                powers[J] = _gf2_clmul(powers[J - 1], inv, mask)
            series = powers[J]
            shift = J * e - k
            for r in range(1, bits + 1):
                t = r - shift
                if t >= 0 and (series >> t) & 1:
                    V[i, r - 1] |= 1 << (bits - j)
    return V


class SobolSequence(DigitalNetBase2):
    """Sobol' (t,s)-sequence in base 2.

    Uses the standard Joe-Kuo direction numbers for ``dim <= 1111`` — exact ``(t,m,s)``-net balance
    per ``generate_block`` and set-identical to ``scipy.stats.qmc.Sobol``. Beyond 1111 dimensions it
    falls back to the GF(2) machinery with canonical initial values.
    """

    def __init__(self, dim=1, random_state=None, init="canonical", standard_table=True,
                 polys=None):
        dm = None
        if standard_table and polys is None and dim <= _dn.MAX_TABLE_DIM:
            dm = _dn.direction_matrix(dim)
        super().__init__(dim, polys=polys, random_state=random_state, init=init,
                         direction_matrix=dm)


class NiederreiterSequence(DigitalNetBase2):
    """Niederreiter's base-2 ``(t, s)``-sequence.

    ``construction="niederreiter"`` (default) is the true construction of Niederreiter (1988) as
    implemented by Bratley, Fox & Niederreiter (1992): the first ``s`` irreducible polynomials over GF(2),
    generator matrices from the Laurent expansions of ``x^k / p_i^J``, giving
    ``t <= sum_i (deg p_i - 1)`` (see :meth:`DigitalNetBase2.t_value`). ``"recurrence"`` keeps the earlier
    Sobol-style recurrence keyed on irreducible polynomials (balance within +-1, no t-value guarantee).
    """

    def __init__(self, dim=1, random_state=None, init="canonical", construction="niederreiter"):
        if construction not in ("niederreiter", "recurrence"):
            raise ValueError("construction must be 'niederreiter' or 'recurrence'")
        self.construction = construction
        if construction == "niederreiter":
            bits = _BITS
            super().__init__(dim, random_state=random_state, init=init,
                             direction_matrix=_niederreiter_direction_matrix(dim, bits))
            self.uses_standard_table = False
        else:
            super().__init__(dim, polys=_niederreiter_polys(dim), random_state=random_state,
                             init=init)


_SEQUENCE_REGISTRY = {
    "sobol": SobolSequence,
    "halton": HaltonSequence,
    "faure": FaureSequence,
    "niederreiter": NiederreiterSequence,
}


def LowDiscrepancy(sequence="sobol", dim=1, random_state=None, **kwargs):
    """Factory/facade: ``LowDiscrepancy("sobol", dim=4).generate(1024)``."""
    try:
        impl = _SEQUENCE_REGISTRY[str(sequence).lower()]
    except KeyError:
        raise ValueError(
            f"unknown sequence {sequence!r}; choose from {sorted(_SEQUENCE_REGISTRY)}"
        ) from None
    return impl(dim=dim, random_state=random_state, **kwargs)
