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

import org.apache.commons.math3.TestUtils;
import org.apache.commons.math3.distribution.ZipfDistribution.ZipfRejectionInversionSampler;
import org.apache.commons.math3.exception.NotStrictlyPositiveException;
import org.apache.commons.math3.random.AbstractRandomGenerator;
import org.apache.commons.math3.random.RandomGenerator;
import org.apache.commons.math3.random.Well1024a;
import org.apache.commons.math3.util.FastMath;
import org.junit.Assert;
import org.junit.Ignore;
import org.junit.Test;

/**
 * Test cases for {@link ZipfDistribution}.
 * Extends IntegerDistributionAbstractTest.
 * See class javadoc for IntegerDistributionAbstractTest for details.
 */
public class ZipfDistributionTest extends IntegerDistributionAbstractTest {

    /**
     * Constructor to override default tolerance.
     */
    public ZipfDistributionTest() {
        setTolerance(1e-12);
    }

    @Test(expected=NotStrictlyPositiveException.class)
    public void testPreconditions1() {
        new ZipfDistribution(0, 1);
    }

    @Test(expected=NotStrictlyPositiveException.class)
    public void testPreconditions2() {
        new ZipfDistribution(1, 0);
    }

    //-------------- Implementations for abstract methods -----------------------

    /** Creates the default discrete distribution instance to use in tests. */
    @Override
    public IntegerDistribution makeDistribution() {
        return new ZipfDistribution(10, 1);
    }

    /** Creates the default probability density test input values */
    @Override
    public int[] makeDensityTestPoints() {
        return new int[] {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    }

    /**
     * Creates the default probability density test expected values.
     * Reference values are from R, version 2.15.3 (VGAM package 0.9-0).
     */
    @Override
    public double[] makeDensityTestValues() {
        return new double[] {0d, 0d, 0.341417152147, 0.170708576074, 0.113805717382, 0.0853542880369, 0.0682834304295,
            0.0569028586912, 0.0487738788782, 0.0426771440184, 0.0379352391275, 0.0341417152147, 0};
    }

    /**
     * Creates the default logarithmic probability density test expected values.
     * Reference values are from R, version 2.14.1.
     */
    @Override
    public double[] makeLogDensityTestValues() {
        return new double[] {Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY,
            -1.07465022926458, -1.76779740982453, -2.17326251793269, -2.46094459038447,
            -2.68408814169868, -2.86640969849264, -3.0205603783199, -3.15409177094442,
            -3.2718748066008, -3.37723532225863, Double.NEGATIVE_INFINITY};
    }

    /** Creates the default cumulative probability density test input values */
    @Override
    public int[] makeCumulativeTestPoints() {
        return makeDensityTestPoints();
    }

    /** Creates the default cumulative probability density test expected values */
    @Override
    public double[] makeCumulativeTestValues() {
        return new double[] {0, 0, 0.341417152147, 0.512125728221, 0.625931445604, 0.71128573364,
            0.77956916407, 0.836472022761, 0.885245901639, 0.927923045658, 0.965858284785, 1d, 1d};
        }

    /** Creates the default inverse cumulative probability test input values */
    @Override
    public double[] makeInverseCumulativeTestPoints() {
        return new double[] {0d, 0.001d, 0.010d, 0.025d, 0.050d, 0.3413d, 0.3415d, 0.999d,
                0.990d, 0.975d, 0.950d, 0.900d, 1d};
        }

    /** Creates the default inverse cumulative probability density test expected values */
    @Override
    public int[] makeInverseCumulativeTestValues() {
        return new int[] {1, 1, 1, 1, 1, 1, 2, 10, 10, 10, 9, 8, 10};
    }

    @Test
    public void testMoments() {
        final double tol = 1e-9;
        ZipfDistribution dist;

        dist = new ZipfDistribution(2, 0.5);
        Assert.assertEquals(dist.getNumericalMean(), Math.sqrt(2), tol);
        Assert.assertEquals(dist.getNumericalVariance(), 0.24264068711928521, tol);
    }


    /**
     * Test sampling for various number of points and exponents.
     */
    @Test
    public void testSamplingExtended() {
        int sampleSize = 1000;

        int[] numPointsValues = {
            2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100
        };
        double[] exponentValues = {
            1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 2e-1, 5e-1,
            1. - 1e-9, 1.0, 1. + 1e-9, 1.1, 1.2, 1.3, 1.5, 1.6, 1.7, 1.8, 2.0,
            2.5, 3.0, 4., 5., 6., 7., 8., 9., 10., 20., 30., 100., 150.
        };

        for (int numPoints : numPointsValues) {
            for (double exponent : exponentValues) {
                double weightSum = 0.;
                double[] weights = new double[numPoints];
                for (int i = numPoints; i>=1; i-=1) {
                    weights[i-1] = Math.pow(i, -exponent);
                    weightSum += weights[i-1];
                }

                ZipfDistribution distribution = new ZipfDistribution(numPoints, exponent);
                distribution.reseedRandomGenerator(6); // use fixed seed, the test is expected to fail for more than 50% of all seeds because each test case can fail with probability 0.001, the chance that all test cases do not fail is 0.999^(32*22) = 0.49442874426

                double[] expectedCounts = new double[numPoints];
                long[] observedCounts = new long[numPoints];
                for (int i = 0; i < numPoints; i++) {
                    expectedCounts[i] = sampleSize * (weights[i]/weightSum);
                }
                int[] sample = distribution.sample(sampleSize);
                for (int s : sample) {
                    observedCounts[s-1]++;
                }
                TestUtils.assertChiSquareAccept(expectedCounts, observedCounts, 0.001);
            }
        }
    }

    @Test
    public void testSamplerHelper1() {
        final double tol = 1e-12;
        final double[] testValues = {
            Math.nextUp(-1.), -1e-1, -1e-2, -1e-3, -1e-4, -1e-5, -1e-6, -1e-7, -1e-8,
            -1e-9, -1e-10, -1e-11, 0., 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6,
            1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0
        };
        for (final double testValue : testValues) {
            final double expected = Math.log1p(testValue);
            TestUtils.assertRelativelyEquals(expected, ZipfRejectionInversionSampler.helper1(testValue)*testValue, tol);
        }
    }


    @Test
    public void testSamplerHelper1Minus1() {
        Assert.assertEquals(Double.POSITIVE_INFINITY, ZipfRejectionInversionSampler.helper1(-1d), 0d);
    }

    @Test
    public void testSamplerHelper2() {
        final double tol = 1e-12;
        final double[] testValues = {
            -1e0, -1e-1, -1e-2, -1e-3, -1e-4, -1e-5, -1e-6, -1e-7, -1e-8,
            -1e-9, -1e-10, -1e-11, 0., 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6,
            1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0
        };
        for (double testValue : testValues) {
            final double expected = Math.expm1(testValue);
            TestUtils.assertRelativelyEquals(expected, ZipfRejectionInversionSampler.helper2(testValue)*testValue, tol);
        }
    }

    @Ignore
    @Test
    public void testSamplerPerformance() {
        int[] numPointsValues = {1, 2, 5, 10, 100, 1000, 10000};
        double[] exponentValues = {1e-3, 1e-2, 1e-1, 1., 2., 5., 10.};
        int  numGeneratedSamples = 1000000;

        long sum = 0;

        for (int numPoints : numPointsValues) {
            for (double exponent : exponentValues) {
                long start = System.currentTimeMillis();
                final int[] randomNumberCounter = new int[1];

                RandomGenerator randomGenerator  = new AbstractRandomGenerator() {

                    private final RandomGenerator r = new Well1024a(0L);

                    @Override
                    public void setSeed(long seed) {
                    }

                    @Override
                    public double nextDouble() {
                        randomNumberCounter[0]+=1;
                        return r.nextDouble();
                    }
                };

                final ZipfDistribution distribution = new ZipfDistribution(randomGenerator, numPoints, exponent);
                for (int i = 0; i < numGeneratedSamples; ++i) {
                    sum += distribution.sample();
                }

                long end = System.currentTimeMillis();
                System.out.println("n = " + numPoints + ", exponent = " + exponent + ", avg number consumed random values = " + (double)(randomNumberCounter[0])/numGeneratedSamples + ", measured time = " + (end-start)/1000. + "s");
            }
        }
        System.out.println(sum);
    }

    // -------------- survival function (ported from Commons Statistics)

    /** Values from Commons Statistics test.zipf.3.properties (scipy.stats zipfian(2.23, 15)). */
    @Test
    public void testSurvivalProbabilityBody() {
        final ZipfDistribution dist = new ZipfDistribution(15, 2.23);
        verifySurvivalProbabilities(dist,
            new int[] {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
            new double[] {1., 0.3075325020097986, 0.15992701445937288, 0.10016585760839346,
                          0.06870246038291498, 0.049573283443604024, 0.03683467156771332,
                          0.027801697473517854, 0.021094999901518467, 0.01593750748702539,
                          0.01185995655971061, 0.008563148175057236, 0.0058478019355387234,
                          0.003576338667001895, 0.0016508814447150884, 0.},
            5e-14);
        // Commons Statistics test.zipf.1.properties
        verifyInverseSurvivalProbabilities(new ZipfDistribution(10, 1.0),
            new double[] {1, 0.999, 0.990, 0.975, 0.950, 0.6587, 0.6585, 0.001, 0.010, 0.025, 0.050, 0.100, 0},
            new int[] {1, 1, 1, 1, 1, 1, 2, 10, 10, 10, 9, 8, 10});
        for (int x = 0; x <= 16; x++) {
            Assert.assertEquals(1.0, dist.survivalProbability(x) + dist.cumulativeProbability(x), 1e-15);
        }
    }

    /**
     * Upper tail values where 1 - cdf loses digits. Values for n = 1500 and 15000 from
     * Commons Statistics test.zipf.5/6.properties (scipy.stats); values for n = 60 from
     * Commons Statistics ZipfDistributionTest (Matlab VPA) and mpmath (50 digits).
     */
    @Test
    public void testSurvivalProbabilityUpperTail() {
        verifySurvivalProbabilities(new ZipfDistribution(1500, 2.23),
            new int[] {1000, 1400, 1480, 1490, 1498, 1499, 1500},
            new double[] {4.4244510744057607e-05, 6.0610877713223825e-06, 1.1393007716559116e-06,
                          5.6538900821481440e-07, 1.1240479643928405e-07, 5.6160607179436723e-08, 0},
            1e-12);
        verifySurvivalProbabilities(new ZipfDistribution(15000, 1.03),
            new int[] {14000, 14900, 14990, 14998, 14999, 15000},
            new double[] {5.7940226224110197e-03, 5.6121713038718817e-04, 5.5948036817508440e-05,
                          1.1186533445113472e-05, 5.5930746806645358e-06, 0},
            1e-12);
        final double k60e10 = 1.00099457512781807511565108861;
        verifySurvivalProbabilities(new ZipfDistribution(60, 10),
            new int[] {1, 2, 10, 57, 59},
            new double[] {9.9358693096920804658e-4, 1.7994730706482663815e-5, 6.9199777944585744197e-11,
                          0.00000000000000000593155740928262062795573723513 / k60e10,
                          0.0000000000000000016538171687920201866246676489 / k60e10},
            1e-14);
        final double k60e505 = 1.00000000000000062803698427773;
        verifySurvivalProbabilities(new ZipfDistribution(60, 50.5),
            new int[] {57, 59},
            new double[] {1.41783221158702775324465028711e-89 / k60e505,
                          1.59720939322646230873883366414e-90 / k60e505},
            1e-14);
        verifySurvivalProbabilities(new ZipfDistribution(60, 100.5),
            new int[] {57, 59},
            new double[] {7.23087851232732627244617172568e-178, 1.9760564023408181841715991846e-179},
            1e-14);
    }

    @Test
    public void testSurvivalProbabilitySupportBounds() {
        final ZipfDistribution dist = new ZipfDistribution(20, 1.5);
        Assert.assertEquals(1.0, dist.survivalProbability(Integer.MIN_VALUE), 0.0);
        Assert.assertEquals(1.0, dist.survivalProbability(0), 0.0);
        Assert.assertEquals(dist.probability(20), dist.survivalProbability(19), 1e-16 * dist.probability(20));
        Assert.assertEquals(0.0, dist.survivalProbability(20), 0.0);
        Assert.assertEquals(0.0, dist.survivalProbability(Integer.MAX_VALUE), 0.0);
        final ZipfDistribution one = new ZipfDistribution(1, 1.5);
        Assert.assertEquals(1.0, one.survivalProbability(0), 0.0);
        Assert.assertEquals(0.0, one.survivalProbability(1), 0.0);
        verifyInverseSurvivalProbabilities(one, new double[] {1, 0.5, 0}, new int[] {1, 1, 1});
    }

    @Test
    public void testInverseSurvivalProbabilityRoundTrip() {
        final ZipfDistribution dist = new ZipfDistribution(60, 10);
        verifyInverseSurvivalRoundTrip(dist, 1, 60);
        verifyInverseSurvivalDefinition(dist, 1e-12, 1e-17, 0.3);
        Assert.assertEquals(57, dist.inverseSurvivalProbability(5.93e-18));
        Assert.assertEquals(58, dist.inverseSurvivalProbability(5.92e-18));
        verifyInverseSurvivalRoundTrip(new ZipfDistribution(1500, 2.23), 1, 1500);
    }

    /**
     * Survival values in the head of the distribution (survival probability
     * above 1/2), computed from the head sum. Reference values computed with
     * mpmath (50 and 80 digits, agreeing) as
     * (zeta(s, x + 1) - zeta(s, N + 1)) / (zeta(s, 1) - zeta(s, N + 1)),
     * with harmonic numbers for s = 1.
     */
    @Test
    public void testSurvivalProbabilityHead() {
        verifySurvivalProbabilities(new ZipfDistribution(100000, 1.0),
            new int[] {1, 10, 100, 200},
            new double[] {0.91728801378753094147, 0.75773921816101820595,
                          0.57094170228211975853, 0.51381638526251265664},
            1e-14);
        verifySurvivalProbabilities(new ZipfDistribution(100000, 0.5),
            new int[] {1, 1000, 20000},
            new double[] {0.99841520580530420728, 0.90205812008249872413,
                          0.55406126953570872958},
            1e-14);
    }

    /**
     * The survival function switches from the head sum to the tail sum where
     * the cumulative probability passes 1/2; it must not increase across it.
     */
    @Test
    public void testSurvivalProbabilityMonotoneAtSwitchPoint() {
        final int[] n = {1000, 100000};
        final double[] exponents = {0.01, 0.5, 1, 2, 5};
        for (final int ni : n) {
            for (final double s : exponents) {
                final ZipfDistribution dist = new ZipfDistribution(null, ni, s);
                final int median = dist.inverseCumulativeProbability(0.5);
                double previous = dist.survivalProbability(Math.max(0, median - 200) - 1);
                for (int x = Math.max(0, median - 200); x <= Math.min(ni, median + 200); x++) {
                    final double sf = dist.survivalProbability(x);
                    Assert.assertTrue("n=" + ni + " s=" + s + " x=" + x, sf <= previous);
                    previous = sf;
                }
            }
        }
    }

    /**
     * The inverse decides most bisection steps from the head sum, without the
     * O(N - x) tail sum of the survival function: it must still return the
     * smallest x with sf(x) <= p, also for p equal to (or next to) a value of
     * the survival function.
     */
    @Test
    public void testInverseSurvivalProbabilityDefinition() {
        final int[] n = {1000, 100000};
        final double[] exponents = {0.01, 0.5, 1, 2, 5};
        for (final int ni : n) {
            for (final double s : exponents) {
                final ZipfDistribution dist = new ZipfDistribution(null, ni, s);
                verifyInverseSurvivalDefinition(dist, 0.999, 0.9, 0.7, 0.5, 0.3, 0.1, 1e-2, 1e-3, 1e-6, 1e-9);
                for (int x = 1; x < ni; x += ni / 50 + 1) {
                    final double sf = dist.survivalProbability(x);
                    if (sf > 0 && sf < 1) {
                        verifyInverseSurvivalDefinition(dist, sf, Math.nextUp(sf), FastMath.nextAfter(sf, 0));
                    }
                }
            }
        }
    }

    /**
     * The inverse must not evaluate the survival function on the first half
     * of the support (where its tail sum costs O(N - x) >= O(N / 2)) at every
     * bisection step: with N = 100000 the bisection takes about 17 steps.
     */
    @Test
    public void testInverseSurvivalProbabilityEvaluatesFewTailSums() {
        final int n = 100000;
        final int[] calls = {0};
        final ZipfDistribution dist = new ZipfDistribution(null, n, 1.0) {
            private static final long serialVersionUID = 1L;

            @Override
            public double survivalProbability(int x) {
                if (x <= n / 2) {
                    calls[0]++;
                }
                return super.survivalProbability(x);
            }
        };
        for (final double p : new double[] {0.9, 0.6, 0.5, 0.3, 0.1, 1e-3}) {
            calls[0] = 0;
            final int x = dist.inverseSurvivalProbability(p);
            Assert.assertTrue("p=" + p + ": " + calls[0] + " survival function evaluations", calls[0] <= 3);
            verifyInverseSurvivalDefinition(dist, p);
            Assert.assertEquals(dist.inverseCumulativeProbability(1 - p), x);
        }
    }
}
