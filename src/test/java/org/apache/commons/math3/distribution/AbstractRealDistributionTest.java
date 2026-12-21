/*
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.apache.commons.math3.distribution;

import org.apache.commons.math3.analysis.UnivariateFunction;
import org.apache.commons.math3.analysis.integration.RombergIntegrator;
import org.apache.commons.math3.analysis.integration.UnivariateIntegrator;
import org.apache.commons.math3.exception.OutOfRangeException;
import org.junit.Assert;
import org.junit.Test;

/** Various tests related to MATH-699. */
public class AbstractRealDistributionTest {

    @Test
    public void testContinuous() {
        final double x0 = 0.0;
        final double x1 = 1.0;
        final double x2 = 2.0;
        final double x3 = 3.0;
        final double p12 = 0.5;
        final AbstractRealDistribution distribution;
        distribution = new AbstractRealDistribution(null) {
            private static final long serialVersionUID = 1L;

            public double cumulativeProbability(final double x) {
                if ((x < x0) || (x > x3)) {
                    throw new OutOfRangeException(x, x0, x3);
                }
                if (x <= x1) {
                    return p12 * (x - x0) / (x1 - x0);
                } else if (x <= x2) {
                    return p12;
                } else if (x <= x3) {
                    return p12 + (1.0 - p12) * (x - x2) / (x3 - x2);
                }
                return 0.0;
            }

            public double density(final double x) {
                if ((x < x0) || (x > x3)) {
                    throw new OutOfRangeException(x, x0, x3);
                }
                if (x <= x1) {
                    return p12 / (x1 - x0);
                } else if (x <= x2) {
                    return 0.0;
                } else if (x <= x3) {
                    return (1.0 - p12) / (x3 - x2);
                }
                return 0.0;
            }

            public double getNumericalMean() {
                return ((x0 + x1) * p12 + (x2 + x3) * (1.0 - p12)) / 2.0;
            }

            public double getNumericalVariance() {
                final double meanX = getNumericalMean();
                final double meanX2;
                meanX2 = ((x0 * x0 + x0 * x1 + x1 * x1) * p12 + (x2 * x2 + x2
                        * x3 + x3 * x3)
                        * (1.0 - p12)) / 3.0;
                return meanX2 - meanX * meanX;
            }

            public double getSupportLowerBound() {
                return x0;
            }

            public double getSupportUpperBound() {
                return x3;
            }

            public boolean isSupportConnected() {
                return false;
            }

            public boolean isSupportLowerBoundInclusive() {
                return true;
            }

            public boolean isSupportUpperBoundInclusive() {
                return true;
            }

            @Override
            public double probability(final double x) {
                throw new UnsupportedOperationException();
            }
        };
        final double expected = x1;
        final double actual = distribution.inverseCumulativeProbability(p12);
        Assert.assertEquals("", expected, actual,
                distribution.getSolverAbsoluteAccuracy());
        // The survival function 1 - p12 has the same plateau on [x1, x2].
        Assert.assertEquals("", expected,
                distribution.inverseSurvivalProbability(1 - p12),
                distribution.getSolverAbsoluteAccuracy());
    }

    @Test
    public void testDiscontinuous() {
        final double x0 = 0.0;
        final double x1 = 0.25;
        final double x2 = 0.5;
        final double x3 = 0.75;
        final double x4 = 1.0;
        final double p12 = 1.0 / 3.0;
        final double p23 = 2.0 / 3.0;
        final AbstractRealDistribution distribution;
        distribution = new AbstractRealDistribution(null) {
            private static final long serialVersionUID = 1L;

            public double cumulativeProbability(final double x) {
                if ((x < x0) || (x > x4)) {
                    throw new OutOfRangeException(x, x0, x4);
                }
                if (x <= x1) {
                    return p12 * (x - x0) / (x1 - x0);
                } else if (x <= x2) {
                    return p12;
                } else if (x <= x3) {
                    return p23;
                } else {
                    return (1.0 - p23) * (x - x3) / (x4 - x3) + p23;
                }
            }

            public double density(final double x) {
                if ((x < x0) || (x > x4)) {
                    throw new OutOfRangeException(x, x0, x4);
                }
                if (x <= x1) {
                    return p12 / (x1 - x0);
                } else if (x <= x2) {
                    return 0.0;
                } else if (x <= x3) {
                    return 0.0;
                } else {
                    return (1.0 - p23) / (x4 - x3);
                }
            }

            public double getNumericalMean() {
                final UnivariateFunction f = new UnivariateFunction() {

                    public double value(final double x) {
                        return x * density(x);
                    }
                };
                final UnivariateIntegrator integrator = new RombergIntegrator();
                return integrator.integrate(Integer.MAX_VALUE, f, x0, x4);
            }

            public double getNumericalVariance() {
                final double meanX = getNumericalMean();
                final UnivariateFunction f = new UnivariateFunction() {

                    public double value(final double x) {
                        return x * x * density(x);
                    }
                };
                final UnivariateIntegrator integrator = new RombergIntegrator();
                final double meanX2 = integrator.integrate(Integer.MAX_VALUE,
                        f, x0, x4);
                return meanX2 - meanX * meanX;
            }

            public double getSupportLowerBound() {
                return x0;
            }

            public double getSupportUpperBound() {
                return x4;
            }

            public boolean isSupportConnected() {
                return false;
            }

            public boolean isSupportLowerBoundInclusive() {
                return true;
            }

            public boolean isSupportUpperBoundInclusive() {
                return true;
            }

            @Override
            public double probability(final double x) {
                throw new UnsupportedOperationException();
            }
        };
        final double expected = x2;
        final double actual = distribution.inverseCumulativeProbability(p23);
        Assert.assertEquals("", expected, actual,
                distribution.getSolverAbsoluteAccuracy());
        // The survival function jumps from 1 - p12 to 1 - p23 at x2.
        Assert.assertEquals("", expected,
                distribution.inverseSurvivalProbability(1 - p23),
                distribution.getSolverAbsoluteAccuracy());

    }

    /**
     * Unit exponential distribution defined only by its cdf and an accurate
     * survival function, so inverseSurvivalProbability is the default root search.
     */
    private static AbstractRealDistribution exponential(final boolean withMoments) {
        return new AbstractRealDistribution(null) {
            private static final long serialVersionUID = 1L;

            public double cumulativeProbability(final double x) {
                return x <= 0 ? 0 : 1 - Math.exp(-x);
            }

            @Override
            public double survivalProbability(final double x) {
                return x <= 0 ? 1 : Math.exp(-x);
            }

            public double density(final double x) {
                return x < 0 ? 0 : Math.exp(-x);
            }

            public double getNumericalMean() {
                // NaN moments make the bracket search double from 1.
                return withMoments ? 1 : Double.NaN;
            }

            public double getNumericalVariance() {
                return withMoments ? 1 : Double.NaN;
            }

            public double getSupportLowerBound() {
                return 0;
            }

            public double getSupportUpperBound() {
                return Double.POSITIVE_INFINITY;
            }

            public boolean isSupportLowerBoundInclusive() {
                return true;
            }

            public boolean isSupportUpperBoundInclusive() {
                return false;
            }

            public boolean isSupportConnected() {
                return true;
            }
        };
    }

    /**
     * Standard Cauchy distribution defined by an accurate cdf and survival
     * function; it has no moments, so both brackets are found by doubling.
     */
    private static AbstractRealDistribution cauchy() {
        return new AbstractRealDistribution(null) {
            private static final long serialVersionUID = 1L;

            public double cumulativeProbability(final double x) {
                return x < 0 ? Math.atan(-1 / x) / Math.PI : 0.5 + Math.atan(x) / Math.PI;
            }

            @Override
            public double survivalProbability(final double x) {
                return cumulativeProbability(-x);
            }

            public double density(final double x) {
                return 1 / (Math.PI * (1 + x * x));
            }

            public double getNumericalMean() {
                return Double.NaN;
            }

            public double getNumericalVariance() {
                return Double.NaN;
            }

            public double getSupportLowerBound() {
                return Double.NEGATIVE_INFINITY;
            }

            public double getSupportUpperBound() {
                return Double.POSITIVE_INFINITY;
            }

            public boolean isSupportLowerBoundInclusive() {
                return false;
            }

            public boolean isSupportUpperBoundInclusive() {
                return false;
            }

            public boolean isSupportConnected() {
                return true;
            }
        };
    }

    @Test
    public void testInverseSurvivalTinyProbabilities() {
        // The root search uses the survival function, so it stays accurate
        // far below the solvers' default function value accuracy (1e-15).
        for (final boolean withMoments : new boolean[] {true, false}) {
            final AbstractRealDistribution dist = exponential(withMoments);
            for (final double p : new double[] {0.9, 0.5, 1e-3, 1e-20, 1e-100, 1e-300, Double.MIN_NORMAL}) {
                final double expected = -Math.log(p);
                Assert.assertEquals("p=" + p, expected, dist.inverseSurvivalProbability(p),
                                    1e-14 * expected + dist.getSolverAbsoluteAccuracy());
            }
            Assert.assertEquals(0, dist.inverseSurvivalProbability(1), 0);
            Assert.assertEquals(Double.POSITIVE_INFINITY, dist.inverseSurvivalProbability(0), 0);
        }
    }

    @Test
    public void testInverseSurvivalBracketByDoubling() {
        final AbstractRealDistribution dist = cauchy();
        // The quantile with survival probability p is cot(pi p).
        // For p close to 1 the quantile is only determined to about
        // ulp(1) / (1 - p) relative, so the tolerance grows accordingly.
        for (final double p : new double[] {1e-20, 1e-10, 1e-3, 0.25, 0.75, 1 - 1e-3}) {
            final double q = 1 - p;
            final double expected = p < 0.5 ?
                1 / Math.tan(Math.PI * p) :
                -1 / Math.tan(Math.PI * q);
            final double rel = p < 0.5 ? 1e-13 : 1e-13 + 1e-16 / q;
            Assert.assertEquals("p=" + p, expected, dist.inverseSurvivalProbability(p),
                                rel * Math.abs(expected) + dist.getSolverAbsoluteAccuracy());
        }
        Assert.assertEquals(Double.NEGATIVE_INFINITY, dist.inverseSurvivalProbability(1), 0);
        Assert.assertEquals(Double.POSITIVE_INFINITY, dist.inverseSurvivalProbability(0), 0);
    }

    /**
     * A distribution with an atom of mass 1/2 at its support lower bound 0 and
     * the rest uniform on (0, 1]: for p >= P(X > 0) = 1/2 the inverse survival
     * probability inf{x : P(X > x) <= p} is the lower bound.
     */
    @Test
    public void testInverseSurvivalAtomAtLowerBound() {
        final AbstractRealDistribution dist = new AbstractRealDistribution(null) {
            private static final long serialVersionUID = 1L;

            public double density(double x) {
                return x > 0 && x <= 1 ? 0.5 : 0;
            }
            public double cumulativeProbability(double x) {
                return x < 0 ? 0 : x >= 1 ? 1 : 0.5 + 0.5 * x;
            }
            public double getNumericalMean() {
                return 0.25;
            }
            public double getNumericalVariance() {
                return 7.0 / 48;
            }
            public double getSupportLowerBound() {
                return 0;
            }
            public double getSupportUpperBound() {
                return 1;
            }
            public boolean isSupportLowerBoundInclusive() {
                return true;
            }
            public boolean isSupportUpperBoundInclusive() {
                return true;
            }
            public boolean isSupportConnected() {
                return true;
            }
        };
        for (final double p : new double[] {1, 0.9, 0.5}) {
            Assert.assertEquals("p=" + p, 0, dist.inverseSurvivalProbability(p), 0);
        }
        for (final double p : new double[] {0.4, 0.25, 1e-3}) {
            // P(X > x) = 0.5 (1 - x) on (0, 1)
            Assert.assertEquals("p=" + p, 1 - 2 * p, dist.inverseSurvivalProbability(p),
                                dist.getSolverAbsoluteAccuracy());
        }
    }

    @Test
    public void testSurvivalProbabilityDefault() {
        // Without an override the survival function is 1 - cdf.
        final AbstractRealDistribution dist = new UniformRealDistribution(0, 3);
        for (final double x : new double[] {-1, 0, 0.5, 1.5, 2.9, 3, 4}) {
            Assert.assertEquals(1 - dist.cumulativeProbability(x), dist.survivalProbability(x), 0);
        }
    }
}
