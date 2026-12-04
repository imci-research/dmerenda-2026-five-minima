"""Certify the five minima by rational decimal-grid interval arithmetic.

The derivatives are computed by the quotient rule, separately from the
centered covariance formulas in certify_minima.py.
"""

import argparse
import json
from fractions import Fraction
from pathlib import Path

SCALE = 10**100


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def lower(q):
    q = Fraction(q)
    return Fraction(q.numerator * SCALE // q.denominator, SCALE)


def upper(q):
    return -lower(-Fraction(q))


class Interval:
    def __init__(self, value, hi=None):
        if isinstance(value, Interval):
            self.lo, self.hi = value.lo, value.hi
        else:
            self.lo = lower(value)
            self.hi = upper(value if hi is None else hi)
        require(self.lo <= self.hi, 'Invalid interval')

    def __add__(self, other):
        other = Interval(other)
        return Interval(self.lo + other.lo, self.hi + other.hi)

    __radd__ = __add__

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + (-Interval(other))

    def __rsub__(self, other):
        return Interval(other) + (-self)

    def __mul__(self, other):
        other = Interval(other)
        products = [a * b for a in (self.lo, self.hi)
                    for b in (other.lo, other.hi)]
        return Interval(min(products), max(products))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = Interval(other)
        if other.lo <= 0 <= other.hi:
            raise ZeroDivisionError('Interval contains zero')
        return self * Interval(1 / other.hi, 1 / other.lo)

    def __rtruediv__(self, other):
        return Interval(other) / self

    def mag(self):
        return max(abs(self.lo), abs(self.hi))

    def mid(self):
        return (self.lo + self.hi) / 2


def exp_pos(q):
    require(q >= 0, 'Nonnegative exponential argument required')
    halvings = 0
    while q > Fraction(1, 16):
        q /= 2
        halvings += 1
    term = total = Fraction(1)
    for k in range(1, 81):
        term = term * q / k
        total += term
    # Twice the first omitted term bounds the remaining positive series.
    result = Interval(total, total + 2 * term * q / 81)
    for _ in range(halvings):
        result = result * result
    return result


def exp_at(q):
    return exp_pos(q) if q >= 0 else 1 / exp_pos(-q)


def exp(value):
    return Interval(exp_at(value.lo).lo, exp_at(value.hi).hi)


def dot(a, b):
    return sum((u * v for u, v in zip(a, b)), Interval(0))


def jets(x, centers, coefficients, shift):
    """Enclose derivatives of V = ||x||**2 / 2 + U / Z."""
    r = [ci * exp(dot(ai, x) - shift) for ai, ci in zip(centers, coefficients)]
    Z = sum(r, Interval(0))
    require(Z.lo > 0, 'Nonpositive denominator')
    E = [dot(ai, ai) / 2 - dot(ai, x) for ai in centers]
    U = sum((ri * ei for ri, ei in zip(r, E)), Interval(0))
    f = U / Z
    Zj = [sum((r[i] * centers[i][j] for i in range(3)), Interval(0))
          for j in range(2)]
    Uj = [sum((r[i] * centers[i][j] * (E[i] - 1) for i in range(3)),
              Interval(0)) for j in range(2)]
    fj = [(Uj[j] - f * Zj[j]) / Z for j in range(2)]
    g = [x[j] + fj[j] for j in range(2)]
    H = []
    for j in range(2):
        row = []
        for k in range(2):
            Zjk = sum((r[i] * centers[i][j] * centers[i][k]
                       for i in range(3)), Interval(0))
            Ujk = sum((r[i] * centers[i][j] * centers[i][k] * (E[i] - 2)
                       for i in range(3)), Interval(0))
            fjk = (Ujk - f * Zjk - fj[j] * Zj[k] - fj[k] * Zj[j]) / Z
            row.append(Interval(int(j == k)) + fjk)
        H.append(row)
    return g, H


def prove(data):
    require(len(data['centers']) == len(data['coefficients']) == 3,
            'Expected three kernels')
    require(len(data['roots']) == len(data['radii']) == 5,
            'Expected five boxes with radii')
    require(all(len(row) == 2 for row in data['centers'] + data['roots']),
            'Expected two-dimensional coordinates')
    centers = [[Interval(Fraction(v)) for v in row] for row in data['centers']]
    coefficients = [Interval(Fraction(v)) for v in data['coefficients']]
    require(all(ci.lo > 0 for ci in coefficients), 'Nonpositive coefficient')
    boxes = []
    # Bounds appearing in Table 2 of the manuscript.
    eig_bounds = list(map(Fraction, ['0.000012', '0.000002', '0.000013',
                                     '0.49', '0.49']))
    contraction_bounds = list(map(Fraction, ['0.0053', '0.0332', '0.0059',
                                             '0.000001', '0.000001']))
    for i, (center, radius) in enumerate(zip(data['roots'], data['radii'])):
        v = list(map(Fraction, center))
        r = Fraction(radius)
        require(r > 0, 'Nonpositive box radius')
        x = list(map(Interval, v))
        delta = [Interval(-r, r)] * 2
        box = [Interval(y - r, y + r) for y in v]
        require(all(u.lo == u.hi for u in x), 'Inexact decimal center')
        boxes.append(box)
        shift = max(dot(ai, x).hi for ai in centers)
        g, H = jets(x, centers, coefficients, shift)
        _, HB = jets(box, centers, coefficients, shift)
        M = [[H[j][k].mid() for k in range(2)] for j in range(2)]
        det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
        require(det != 0, 'Singular midpoint Hessian')
        Q = [[M[1][1] / det, -M[0][1] / det],
             [-M[1][0] / det, M[0][0] / det]]
        require(Q[0][0] * Q[1][1] - Q[0][1] * Q[1][0] != 0,
                'Singular exact preconditioner')
        R = [
            [
                Interval(int(j == k)) - sum(
                    (Interval(Q[j][n]) * HB[n][k] for n in range(2)),
                    Interval(0),
                )
                for k in range(2)
            ]
            for j in range(2)
        ]
        residual = [-dot([Interval(t) for t in Q[j]], g) + dot(R[j], delta)
                    for j in range(2)]
        contraction = max(sum(t.mag() for t in row) for row in R)
        label = f'Box {i + 1}'
        require(contraction < contraction_bounds[i] < 1,
                f'{label}: contraction bound failed')
        require(all(-r < u.lo and u.hi < r for u in residual),
                f'{label}: inclusion failed')
        determinant = HB[0][0] * HB[1][1] - HB[0][1] * HB[1][0]
        trace = HB[0][0] + HB[1][1]
        require(HB[0][0].lo > 0 and determinant.lo > 0 and trace.lo > 0,
                f'{label}: positive definiteness failed')
        eig = determinant / trace
        require(eig.lo > eig_bounds[i], f'{label}: eigenvalue bound failed')
        print(f'PASS box {i + 1}: contraction < {float(contraction_bounds[i]):g}'
              f' (exact bound), lambda_min > {float(eig_bounds[i]):g}'
              ' (exact bound)')
    for i, box in enumerate(boxes):
        for previous in boxes[:i]:
            require(any(b.hi < c.lo or c.hi < b.lo for b, c in zip(box, previous)),
                    'Overlapping boxes')
    print('PASS: five disjoint strict minima, rational quotient-rule certificate')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, nargs='?', default=Path(__file__).with_name(
        'five_minima_short_boxes.json'))
    path = parser.parse_args().input
    prove(json.loads(path.read_text(), parse_float=Fraction))


if __name__ == '__main__':
    main()
