"""Check the exact rational inequalities in the two-density-mode proof."""

import json
from fractions import Fraction
from pathlib import Path


def require(condition, label):
    if not condition:
        raise ArithmeticError(label)
    print('PASS:', label)


def check_geometry(path):
    data = json.loads(path.read_text(), parse_float=Fraction)
    a = [[Fraction(t) for t in row] for row in data['centers']]
    c = list(map(Fraction, data['coefficients']))
    require(len(a) == len(c) == 3 and all(len(row) == 2 for row in a),
            'three planar centers')
    require(sum(c) == 1 and min(c) > 0,
            'positive normalized effective coefficients')
    require(0 < a[0][0] < min(a[1][0], a[2][0]), 'first coordinates')
    require(a[1][1] < a[0][1] < a[2][1], 'second coordinate ordering')
    require(2 * c[0] < min(c[1], c[2]), 'coefficient dominance for kernel 1')
    require(c[2] < 2 * c[1] and c[1] < 2 * c[2], 'ratios of extreme coefficients')
    require(a[0][1] - a[1][1] > 10 and a[2][1] - a[0][1] > 10
            and a[2][1] - a[1][1] > 30, 'vertical gaps')
    for j in range(3):
        for i in range(j):
            require(sum((u - v)**2 for u, v in zip(a[i], a[j])) < 31**2,
                    f'distance {i + 1},{j + 1} less than 31')
    for j in (1, 2):
        for i in range(3):
            if i != j:
                require(sum((u - v) * v for u, v in zip(a[i], a[j])) < -160,
                        f'(a{i + 1}-a{j + 1}) dot a{j + 1} < -160')
    require(sum((u - v) * (w - v) for u, v, w in zip(a[1], a[0], a[2])) < 0,
            'obtuse angle at kernel 1')
    # e > 2 suffices for the contraction and self-mapping bounds.
    require(Fraction(4 * 31**2, 2**90) < Fraction(1, 2)
            and Fraction(4 * 31, 2**90) < 2,
            'strict mean-map contraction and self-map bounds')


if __name__ == '__main__':
    check_geometry(Path(__file__).with_name('five_minima_short_boxes.json'))
