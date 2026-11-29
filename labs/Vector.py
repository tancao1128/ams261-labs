from __future__ import annotations

import sympy as sp
from sympy import latex


class Vector:
    """
    A simple vector class for symbolic and numeric computations.

    This class is designed for teaching purposes in multivariable calculus,
    linear algebra, and introductory symbolic/numerical computation.
    """

    CANNOT_NORMALIZE_ZERO_VECTOR_MSG = "Cannot normalize the zero vector."
    NO_UNIQUE_DIRECTION_COSINES_MSG = (
        "Cannot compute direction cosines for the zero vector."
    )
    NO_UNIQUE_DIRECTION_ANGLES_MSG = (
        "Cannot compute direction angles for the zero vector."
    )
    ZERO_VECTOR_ANGLE_MSG = "Cannot compute an angle with the zero vector."
    ZERO_VECTOR_PROJECTION_MSG = "Cannot project onto the zero vector."
    DIMENSION_MISMATCH_MSG = "Vectors must have the same dimension."
    CROSS_PRODUCT_DIMENSION_MSG = "Cross product is defined only for 3-dimensional vectors."
    VECTOR_ARGUMENT_MSG = "The argument must be a Vector."
    SCALAR_ARGUMENT_MSG = "Scalar operations require a numeric or symbolic scalar."

    def __init__(self, coordinates):
        try:
            if coordinates is None:
                raise TypeError

            coords = list(coordinates)
            if len(coords) == 0:
                raise ValueError

            self.coordinates = tuple(sp.sympify(x) for x in coords)
            self.dimension = len(self.coordinates)

        except ValueError as exc:
            raise ValueError("The coordinates must be nonempty.") from exc
        except TypeError as exc:
            raise TypeError("The coordinates must be an iterable.") from exc

    def __str__(self):
        return "Vector: ${}$".format(latex(sp.Matrix(self.coordinates)))

    def __repr__(self):
        return f"Vector({self.coordinates})"

    def __len__(self):
        return self.dimension

    def __iter__(self):
        return iter(self.coordinates)

    def __getitem__(self, index):
        return self.coordinates[index]

    def __eq__(self, other):
        if not isinstance(other, Vector):
            return False
        return self.coordinates == other.coordinates

    @staticmethod
    def _sympify_scalar(value):
        if isinstance(value, Vector):
            raise TypeError(Vector.SCALAR_ARGUMENT_MSG)
        return sp.sympify(value)

    def _check_dimension(self, v):
        if not isinstance(v, Vector):
            raise TypeError(self.VECTOR_ARGUMENT_MSG)
        if self.dimension != v.dimension:
            raise ValueError(self.DIMENSION_MISMATCH_MSG)

    # ------------------------------------------------------------
    # Basic vector operations
    # ------------------------------------------------------------

    def plus(self, v):
        self._check_dimension(v)
        return Vector([x + y for x, y in zip(self.coordinates, v.coordinates)])

    def minus(self, v):
        self._check_dimension(v)
        return Vector([x - y for x, y in zip(self.coordinates, v.coordinates)])

    def times_scalar(self, c):
        c = self._sympify_scalar(c)
        return Vector([c * x for x in self.coordinates])

    def __add__(self, other):
        return self.plus(other)

    def __sub__(self, other):
        return self.minus(other)

    def __mul__(self, scalar):
        return self.times_scalar(scalar)

    def __rmul__(self, scalar):
        return self.times_scalar(scalar)

    def __truediv__(self, scalar):
        scalar = self._sympify_scalar(scalar)
        if sp.simplify(scalar) == 0:
            raise ZeroDivisionError("Cannot divide a vector by zero.")
        return self.times_scalar(1 / scalar)

    def __neg__(self):
        return self.times_scalar(-1)

    def __matmul__(self, other):
        return self.dot(other)

    # ------------------------------------------------------------
    # Norm and normalization
    # ------------------------------------------------------------

    def norm(self):
        return sp.sqrt(sum(x**2 for x in self.coordinates))

    def magnitude(self):
        return self.norm()

    def is_zero(self):
        return all(sp.simplify(x) == 0 for x in self.coordinates)

    def normalized(self, round_up=False):
        mag = self.norm()

        if sp.simplify(mag) == 0:
            raise ValueError(self.CANNOT_NORMALIZE_ZERO_VECTOR_MSG)

        result = self.times_scalar(1 / mag)

        if round_up:
            return Vector([sp.N(x, 8) for x in result.coordinates])

        return result

    # ------------------------------------------------------------
    # Dot product and angles
    # ------------------------------------------------------------

    def dot(self, v):
        self._check_dimension(v)
        return sum(x * y for x, y in zip(self.coordinates, v.coordinates))

    def angle_with(self, v, in_degrees=False, round_up=False):
        self._check_dimension(v)

        if self.is_zero() or v.is_zero():
            raise ValueError(self.ZERO_VECTOR_ANGLE_MSG)

        u1 = self.normalized()
        u2 = v.normalized()

        cosine_value = sp.N(u1.dot(u2), 15)

        if cosine_value > 1:
            cosine_value = 1
        elif cosine_value < -1:
            cosine_value = -1

        angle = sp.acos(cosine_value)

        if in_degrees:
            angle = angle * 180 / sp.pi

        if round_up:
            return sp.N(angle, 8)

        return angle

    def get_angle_rad(self, v, round_up=False):
        return self.angle_with(v, in_degrees=False, round_up=round_up)

    def get_angle_deg(self, v, round_up=False):
        return self.angle_with(v, in_degrees=True, round_up=round_up)

    # ------------------------------------------------------------
    # Direction cosines and direction angles
    # ------------------------------------------------------------

    def direction_cosine(self, round_up=False):
        if self.is_zero():
            raise ValueError(self.NO_UNIQUE_DIRECTION_COSINES_MSG)

        result = self.normalized()

        if round_up:
            return Vector([sp.N(x, 8) for x in result.coordinates])

        return result

    def direction_angle(self, in_degrees=True, round_up=False):
        if self.is_zero():
            raise ValueError(self.NO_UNIQUE_DIRECTION_ANGLES_MSG)

        cosines = self.direction_cosine().coordinates
        angles = [sp.acos(c) for c in cosines]

        if in_degrees:
            angles = [angle * 180 / sp.pi for angle in angles]

        if round_up:
            return [sp.N(angle, 8) for angle in angles]

        return angles

    # ------------------------------------------------------------
    # Parallelism, orthogonality, projection
    # ------------------------------------------------------------

    def is_parallel(self, other):
        self._check_dimension(other)
        return self.is_zero() or other.is_zero() or sp.simplify(self.cross_like_test(other)) == 0

    def is_orthogonal(self, other):
        self._check_dimension(other)
        return sp.simplify(self.dot(other)) == 0

    def get_projected_vector(self, other, round_up=True):
        """
        Projection of self onto other.
        """
        self._check_dimension(other)

        if other.is_zero():
            raise ValueError(self.ZERO_VECTOR_PROJECTION_MSG)

        unit_other = other.normalized(round_up=False)
        result = unit_other.times_scalar(self.dot(unit_other))

        if round_up:
            return result.evalf(8)

        return result

    def get_orthogonal_vector(self, other, round_up=True):
        """
        Orthogonal component of self relative to other.
        """
        orthogonal = self.minus(self.get_projected_vector(other, round_up=False))
        if round_up:
            return orthogonal.evalf(8)
        return orthogonal

    def cross_like_test(self, other):
        """
        Helper test for parallelism.

        In dimension 2, checks x1*y2 - x2*y1.
        In dimension 3, checks whether the cross product is zero.
        For other dimensions, falls back to symbolic ratio-based test.
        """
        self._check_dimension(other)

        if self.dimension == 2:
            x1, x2 = self.coordinates
            y1, y2 = other.coordinates
            return sp.simplify(x1 * y2 - x2 * y1)

        if self.dimension == 3:
            return self.cross_product(other).magnitude() ** 2

        if self.is_zero() or other.is_zero():
            return 0

        ratios = []
        for a, b in zip(self.coordinates, other.coordinates):
            if sp.simplify(b) == 0:
                if sp.simplify(a) != 0:
                    return 1
            else:
                ratios.append(sp.simplify(a / b))

        if len(ratios) <= 1:
            return 0

        first = ratios[0]
        for r in ratios[1:]:
            if sp.simplify(r - first) != 0:
                return 1

        return 0

    # ------------------------------------------------------------
    # Cross product
    # ------------------------------------------------------------

    def cross_product(self, other):
        self._check_dimension(other)

        if self.dimension != 3:
            raise ValueError(self.CROSS_PRODUCT_DIMENSION_MSG)

        x1, x2, x3 = self.coordinates
        y1, y2, y3 = other.coordinates

        return Vector([
            x2 * y3 - x3 * y2,
            x3 * y1 - x1 * y3,
            x1 * y2 - x2 * y1,
        ])

    # ------------------------------------------------------------
    # Symbolic vector calculus operations
    # ------------------------------------------------------------

    def vec_diff(self, variable, n=1):
        derivative = [sp.diff(x, variable, n) for x in self.coordinates]
        return Vector(derivative)

    def vec_integrate(self, variable):
        integral = [sp.integrate(x, variable) for x in self.coordinates]
        return Vector(integral)

    def vec_limit(self, variable, value):
        vec_limit = [sp.limit(x, variable, value) for x in self.coordinates]
        return Vector(vec_limit)

    def vec_solve(self, variables):
        equations = [sp.Eq(expr, 0) for expr in self.coordinates]
        return sp.solve(equations, variables)

    def vec_subs(self, variable, value):
        ans = [c.subs(variable, value) for c in self.coordinates]
        return Vector(ans)

    def def_int(self, variable, a, b):
        """
        Definite integral of a vector-valued function from a to b.
        """
        F = self.vec_integrate(variable)
        return F.vec_subs(variable, b).minus(F.vec_subs(variable, a))

    # ------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------

    def to_list(self):
        return list(self.coordinates)

    def simplify(self):
        return Vector([sp.simplify(x) for x in self.coordinates])

    def evalf(self, n=8):
        return Vector([sp.N(x, n) for x in self.coordinates])

    # ------------------------------------------------------------
    # Vector calculus utilities for vector-valued functions
    # ------------------------------------------------------------

    @staticmethod
    def unit_tangent(r, variable):
        """
        Unit tangent vector T(t) for a vector-valued function r.
        Here r should be a function, e.g. r(t) = Vector([...]).
        """
        r_prime = r(variable).vec_diff(variable)
        return Vector([sp.simplify(x) for x in r_prime.normalized().coordinates])

    @staticmethod
    def unit_normal(r, variable):
        """
        Unit normal vector N(t) for a vector-valued function r.
        """
        T = Vector.unit_tangent(r, variable)
        T_prime = T.vec_diff(variable)
        return Vector([sp.simplify(x) for x in T_prime.normalized().coordinates])

    @staticmethod
    def a_T(r, variable):
        """
        Tangential component of acceleration.
        """
        v = r(variable).vec_diff(variable)
        a = v.vec_diff(variable)
        T = Vector.unit_tangent(r, variable)
        return sp.simplify(a.dot(T))

    @staticmethod
    def a_N(r, variable):
        """
        Normal component of acceleration.
        """
        v = r(variable).vec_diff(variable)
        a = v.vec_diff(variable)
        N = Vector.unit_normal(r, variable)
        return sp.simplify(a.dot(N))

    @staticmethod
    def curvature(r, variable):
        """
        Curvature of a space curve r(t).
        kappa = |v x a| / |v|^3
        """
        v = r(variable).vec_diff(variable)
        a = v.vec_diff(variable)

        top = sp.simplify(v.cross_product(a).magnitude())
        bottom = sp.simplify(v.magnitude() ** 3)

        return sp.simplify(top / bottom)