package org.apache.commons.math3.util;

/*
 * Copyright (c) 2003, Oracle and/or its affiliates. All rights reserved.
 * DO NOT ALTER OR REMOVE COPYRIGHT NOTICES OR THIS FILE HEADER.
 *
 * This code is free software; you can redistribute it and/or modify it
 * under the terms of the GNU General Public License version 2 only, as
 * published by the Free Software Foundation.  Oracle designates this
 * particular file as subject to the "Classpath" exception as provided
 * by Oracle in the LICENSE file that accompanied this code.
 *
 * This code is distributed in the hope that it will be useful, but WITHOUT
 * ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
 * FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
 * version 2 for more details (a copy is included in the LICENSE file that
 * accompanied this code).
 *
 * You should have received a copy of the GNU General Public License version
 * 2 along with this work; if not, write to the Free Software Foundation,
 * Inc., 51 Franklin St, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * Please contact Oracle, 500 Oracle Parkway, Redwood Shores, CA 94065 USA
 * or visit www.oracle.com if you need additional information or have any
 * questions.
 */

public class GWTMath {

	/**
	 * Returns the size of an ulp of the argument. An ulp, unit in the last
	 * place, of a {@code double} value is the positive distance between this
	 * floating-point value and the {@code
	 * double} value next larger in magnitude. Note that for non-NaN <i>x</i>,
	 * <code>ulp(-<i>x</i>) == ulp(<i>x</i>)</code>.
	 *
	 * <p>
	 * Special Cases:
	 * <ul>
	 * <li>If the argument is NaN, then the result is NaN.
	 * <li>If the argument is positive or negative infinity, then the result is
	 * positive infinity.
	 * <li>If the argument is positive or negative zero, then the result is
	 * {@code Double.MIN_VALUE}.
	 * <li>If the argument is &plusmn;{@code Double.MAX_VALUE}, then the result
	 * is equal to 2<sup>971</sup>.
	 * </ul>
	 *
	 * @param d
	 *            the floating-point value whose ulp is to be returned
	 * @return the size of an ulp of the argument
	 * @author Joseph D. Darcy
	 * @since 1.5
	 */
	public static double ulp(double d) {
		int exp = getExponent(d);

		switch (exp) {
		case Double.MAX_EXPONENT + 1: // NaN or infinity
			return Math.abs(d);

		case Double.MIN_EXPONENT - 1: // zero or subnormal
			return Double.MIN_VALUE;

		default:
			assert exp <= Double.MAX_EXPONENT
					&& exp >= Double.MIN_EXPONENT;

			// ulp(x) is usually 2^(SIGNIFICAND_WIDTH-1)*(2^ilogb(x))
			exp = exp - (DoubleConsts.SIGNIFICAND_WIDTH - 1);
			if (exp >= Double.MIN_EXPONENT) {
				return powerOfTwoD(exp);
			} else {
				// return a subnormal result; left shift integer
				// representation of Double.MIN_VALUE appropriate
				// number of positions
				return Double.longBitsToDouble(
						1L << (exp - (Double.MIN_EXPONENT
								- (DoubleConsts.SIGNIFICAND_WIDTH - 1))));
			}
		}
	}

	/**
	 * Returns a floating-point power of two in the normal range.
	 */
	static double powerOfTwoD(int n) {
		assert (n >= Double.MIN_EXPONENT
				&& n <= Double.MAX_EXPONENT);
		return Double.longBitsToDouble((((long) n
				+ (long) DoubleConsts.EXP_BIAS) << (DoubleConsts.SIGNIFICAND_WIDTH
						- 1))
				& DoubleConsts.EXP_BIT_MASK);
	}

	// http://grepcode.com/file/repository.grepcode.com/java/root/jdk/openjdk/8u40-b25/java/lang/Math.java#Math.getExponent%28double%29
	/**
	 * Returns the unbiased exponent used in the representation of a
	 * {@code double}. Special cases:
	 *
	 * <ul>
	 * <li>If the argument is NaN or infinite, then the result is
	 * {@link Double#MAX_EXPONENT} + 1.
	 * <li>If the argument is zero or subnormal, then the result is
	 * {@link Double#MIN_EXPONENT} -1.
	 * </ul>
	 * 
	 * @param d
	 *            a {@code double} value
	 * @return the unbiased exponent of the argument
	 * @since 1.6
	 */
	public static int getExponent(double d) {
		/*
		 * Bitwise convert d to long, mask out exponent bits, shift to the right
		 * and then subtract out double's bias adjust to get true exponent
		 * value.
		 */
		// changed from doubleToRawLongBits() for GWT
		return (int) (((Double.doubleToLongBits(d)
				& DoubleConsts.EXP_BIT_MASK) >> (DoubleConsts.SIGNIFICAND_WIDTH
						- 1))
				- DoubleConsts.EXP_BIAS);
	}

	/**
	 * Computes the remainder as prescribed by the IEEE 754 standard, with the
	 * same result as {@link Math#IEEEremainder(double, double)}.
	 * The remainder value is mathematically equal to {@code x - y*n}
	 * where {@code n} is the mathematical integer closest to the exact
	 * mathematical value of the quotient {@code x/y}.
	 * If two mathematical integers are equally close to {@code x/y} then
	 * {@code n} is the integer that is even.
	 * <ul>
	 * <li>If either operand is NaN, the result is NaN.</li>
	 * <li>If the result is zero, its sign equals the sign of the dividend.</li>
	 * <li>If the dividend is an infinity, or the divisor is a zero, or both,
	 * the result is NaN.</li>
	 * <li>If the dividend is finite and the divisor is an infinity, the result
	 * equals the dividend.</li>
	 * <li>If the dividend is a zero and the divisor is finite, the result
	 * equals the dividend.</li>
	 * </ul>
	 * Adapted from {@code AccurateMath.IEEEremainder} of Commons Math 4.
	 *
	 * @param dividend the number to be divided
	 * @param divisor the number by which to divide
	 * @return the remainder, rounded
	 */
	public static double IEEEremainder(double dividend, double divisor) {
		if (Double.isNaN(dividend) || Double.isInfinite(dividend)
				|| Double.isNaN(divisor) || Double.isInfinite(divisor)
				|| divisor == 0.0) {
			// we are in one of the special cases
			if (Double.isInfinite(divisor) && !Double.isNaN(dividend)
					&& !Double.isInfinite(dividend)) {
				return dividend;
			} else {
				return Double.NaN;
			}
		} else {
			// we are in the general case
			// Reduce |dividend| modulo 2 |divisor| with the exact truncating
			// remainder (x is unchanged if 2 |divisor| overflows), then
			// subtract |divisor| at most twice to round the quotient to even,
			// as in fdlibm __ieee754_remainder.
			// All steps are exact: 2 * x only overflows when 2 * x > p holds
			// anyway.
			final double p = Math.abs(divisor);
			double x = Math.abs(dividend) % (2 * p);
			if (2 * x > p) {
				x -= p;
				if (2 * x >= p) {
					x -= p;
				}
			}
			// Restore the sign of the dividend (including -0.0)
			return (dividend < 0 || (dividend == 0 && 1 / dividend < 0)) ? -x
					: x;
		}
	}

}

