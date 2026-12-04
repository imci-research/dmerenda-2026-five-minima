"""Certify strict minima using outward-rounded binary interval arithmetic.

Endpoints are integers in units of 2**(-PREC). The input specifies centers,
effective coefficients and root boxes as decimal strings. The original
Gaussian weights are w_i = c_i exp(||a_i||**2 / 2).
"""

import argparse
import json
import time
from fractions import Fraction
from pathlib import Path

PREC = 384
SCALE = 1 << PREC


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def ceildiv(n, d):
    return -((-n) // d)


class Interval:
    __slots__ = ('lo', 'hi')

    def __init__(self, value=0, hi=None, raw=False):
        if raw:
            self.lo = int(value)
            self.hi = int(value if hi is None else hi)
        elif isinstance(value, Interval):
            self.lo, self.hi = value.lo, value.hi
        else:
            q = Fraction(value)
            self.lo = q.numerator * SCALE // q.denominator
            self.hi = ceildiv(q.numerator * SCALE, q.denominator)
        require(self.lo <= self.hi, 'Invalid interval')

    def __add__(self, other):
        other = Interval(other)
        return Interval(self.lo + other.lo, self.hi + other.hi, raw=True)

    __radd__ = __add__

    def __neg__(self):
        return Interval(-self.hi, -self.lo, raw=True)

    def __sub__(self, other):
        return self + (-Interval(other))

    def __rsub__(self, other):
        return Interval(other) + (-self)

    def __mul__(self, other):
        other = Interval(other)
        products = [
            self.lo * other.lo, self.lo * other.hi,
            self.hi * other.lo, self.hi * other.hi,
        ]
        return Interval(
            min(products) // SCALE,
            ceildiv(max(products), SCALE),
            raw=True,
        )

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = Interval(other)
        if other.lo <= 0 <= other.hi:
            raise ZeroDivisionError('Interval contains zero')
        lower, upper = [], []
        for x in (self.lo, self.hi):
            for y in (other.lo, other.hi):
                if y < 0:
                    numerator, denominator = -x, -y
                else:
                    numerator, denominator = x, y
                lower.append(numerator * SCALE // denominator)
                upper.append(ceildiv(numerator * SCALE, denominator))
        return Interval(min(lower), max(upper), raw=True)

    def __rtruediv__(self, other):
        return Interval(other) / self

    def square(self):
        if self.lo <= 0 <= self.hi:
            hi = ceildiv(max(self.lo**2, self.hi**2), SCALE)
            return Interval(0, hi, raw=True)
        return self * self

    def mag(self):
        return max(abs(self.lo), abs(self.hi))

    def mid(self):
        return Interval((self.lo + self.hi) // 2, raw=True)


def exp_positive_endpoint(n):
    require(n >= 0, 'Nonnegative exponential argument required')
    if n == 0:
        return Interval(1)
    halvings = max(0, (8 * n).bit_length() - SCALE.bit_length() + 1)
    z = Interval(Fraction(n, SCALE * (1 << halvings)))
    require(8 * z.hi <= SCALE, 'Exponential range reduction failed')
    term = total = Interval(1)
    order = 96
    for j in range(1, order + 1):
        term = term * z / j
        total += term
    # Bound the positive Taylor tail by a geometric series.
    tail = (term * z / (order + 1)) / (1 - z / (order + 2))
    total = Interval(total.lo, total.hi + tail.hi, raw=True)
    for _ in range(halvings):
        total = total.square()
    return total


def exp_endpoint(n):
    if n >= 0:
        return exp_positive_endpoint(n)
    return 1 / exp_positive_endpoint(-n)


def exp(value):
    value = Interval(value)
    return Interval(
        exp_endpoint(value.lo).lo,
        exp_endpoint(value.hi).hi,
        raw=True,
    )


def dot(a, b):
    return sum((x * y for x, y in zip(a, b)), Interval(0))


def jets(x, centers, coefficients, offset):
    """Enclose the gradient and Hessian using the centered identities."""
    r = [ci * exp(dot(ai, x) - offset) for ai, ci in zip(centers, coefficients)]
    Z = sum(r, Interval(0))
    p = [ri / Z for ri in r]
    mean = [
        sum((p[i] * centers[i][j] for i in range(3)), Interval(0))
        for j in range(2)
    ]
    U = [[ai[j] - mean[j] for j in range(2)] for ai in centers]
    E = [dot(ai, ai) / 2 - dot(ai, x) for ai in centers]
    avg = dot(p, E)
    e = [ei - avg for ei in E]
    g = [
        x[j] - mean[j]
        + sum((p[i] * e[i] * U[i][j] for i in range(3)), Interval(0))
        for j in range(2)
    ]
    H = [
        [
            Interval(int(j == k)) + sum(
                (p[i] * (e[i] - 2) * U[i][j] * U[i][k] for i in range(3)),
                Interval(0),
            )
            for k in range(2)
        ]
        for j in range(2)
    ]
    return g, H


def dyadic(value):
    """Round to the nearest grid point, breaking ties upwards."""
    q = Fraction(value)
    n = (q.numerator * SCALE * 2 // q.denominator + 1) // 2
    return Interval(n, raw=True)


def certificate(data, root_index, radius):
    centers = [[Interval(v) for v in ai] for ai in data['centers']]
    coefficients = [Interval(v) for v in data['coefficients']]
    require(all(ci.lo > 0 for ci in coefficients), 'Nonpositive coefficient')
    center = [dyadic(v) for v in data['roots'][root_index]]
    r = dyadic(radius).hi
    require(r > 0, 'Nonpositive box radius')
    delta = [Interval(-r, r, raw=True) for _ in range(2)]
    box = [center[j] + delta[j] for j in range(2)]
    offset = Interval(max(dot(ai, center).hi for ai in centers), raw=True)
    g0, H0 = jets(center, centers, coefficients, offset)
    _, HB = jets(box, centers, coefficients, offset)

    M = [[Fraction(H0[i][j].mid().lo, SCALE) for j in range(2)]
         for i in range(2)]
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    require(det != 0, 'Singular midpoint Hessian')
    Q = [
        [dyadic(M[1][1] / det), dyadic(-M[0][1] / det)],
        [dyadic(-M[1][0] / det), dyadic(M[0][0] / det)],
    ]
    det_Q = Q[0][0] * Q[1][1] - Q[0][1] * Q[1][0]
    require(det_Q.lo > 0 or det_Q.hi < 0, 'Singular preconditioner')

    R = [
        [
            Interval(int(i == j)) - sum(
                (Q[i][k] * HB[k][j] for k in range(2)), Interval(0)
            )
            for j in range(2)
        ]
        for i in range(2)
    ]
    shift = [-dot(Q[i], g0) + dot(R[i], delta) for i in range(2)]
    contraction = max(sum(R[i][j].mag() for j in range(2)) for i in range(2))
    included = all(z.lo > -r and z.hi < r for z in shift)
    det_H = HB[0][0] * HB[1][1] - HB[0][1] * HB[1][0]
    positive = HB[0][0].lo > 0 and det_H.lo > 0
    label = f'Box {root_index + 1}'
    require(included, f'{label}: inclusion failed')
    require(contraction < SCALE, f'{label}: contraction failed')
    require(positive, f'{label}: positive definiteness failed')
    eig_lb = det_H / (HB[0][0] + HB[1][1])

    # Floating-point conversions below are for reporting only.
    return {
        'index': root_index,
        'radius': str(radius),
        'included': included,
        'contraction_upper': float(Fraction(contraction, SCALE)),
        'positive_hessian': positive,
        'determinant_lower': float(Fraction(det_H.lo, SCALE)),
        'eigenvalue_lower': float(Fraction(eig_lb.lo, SCALE)),
        'center': [str(Fraction(ai.lo, SCALE)) for ai in center],
        'box_integer_endpoints': [[ai.lo, ai.hi] for ai in box],
        'krawczyk_shift_integer_endpoints': [[ai.lo, ai.hi] for ai in shift],
        'contraction_integer_upper': contraction,
        'hessian_integer_endpoints': [
            [[ai.lo, ai.hi] for ai in row] for row in HB
        ],
    }


def run(path):
    data = json.loads(path.read_text(), parse_float=Fraction)
    require(len(data['centers']) == len(data['coefficients']) == 3,
            'Expected three kernels')
    require(len(data['roots']) == 5, 'Expected five root boxes')
    require(all(len(row) == 2 for row in data['centers'] + data['roots']),
            'Expected two-dimensional coordinates')
    radii = data.get('radii', ['1e-20'] * len(data['roots']))
    require(len(radii) == len(data['roots']), 'Missing box radii')
    start = time.monotonic()
    results = [certificate(data, i, r) for i, r in enumerate(radii)]
    for i, result in enumerate(results):
        a = result['box_integer_endpoints']
        for previous in results[:i]:
            b = previous['box_integer_endpoints']
            require(any(a[k][1] < b[k][0] or b[k][1] < a[k][0]
                        for k in range(2)), 'Overlapping boxes')
    summary_keys = (
        'index', 'radius', 'included', 'contraction_upper',
        'positive_hessian', 'determinant_lower', 'eigenvalue_lower',
    )
    for result in results:
        print({key: result[key] for key in summary_keys})
    report = {
        'precision_bits': PREC,
        'interval_scale': str(SCALE),
        'exact_integer_arithmetic': True,
        'roots': results,
        'elapsed_seconds': time.monotonic() - start,
    }
    path.with_suffix('.certificate.json').write_text(
        json.dumps(report, indent=2)
    )
    print('PASS:', len(results), 'disjoint boxes each contain a unique '
          'strict local minimum; seconds', report['elapsed_seconds'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    run(parser.parse_args().input)


if __name__ == '__main__':
    main()
