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

import org.apache.commons.math3.exception.NotStrictlyPositiveException;
import org.junit.Assert;
import org.junit.Test;

/**
 * Test cases for {@link NormalDistribution}. Extends
 * {@link RealDistributionAbstractTest}. See class javadoc of that class
 * for details.
 *
 */
public class NormalDistributionTest extends RealDistributionAbstractTest {

    //-------------- Implementations for abstract methods -----------------------

    /** Creates the default real distribution instance to use in tests. */
    @Override
    public NormalDistribution makeDistribution() {
        return new NormalDistribution(2.1, 1.4);
    }

    /** Creates the default cumulative probability distribution test input values */
    @Override
    public double[] makeCumulativeTestPoints() {
        // quantiles computed using R
        return new double[] {-2.226325228634938d, -1.156887023657177d, -0.643949578356075d, -0.2027950777320613d, 0.305827808237559d,
                6.42632522863494d, 5.35688702365718d, 4.843949578356074d, 4.40279507773206d, 3.89417219176244d};
    }

    /** Creates the default cumulative probability density test expected values */
    @Override
    public double[] makeCumulativeTestValues() {
        return new double[] {0.001d, 0.01d, 0.025d, 0.05d, 0.1d, 0.999d,
                0.990d, 0.975d, 0.950d, 0.900d};
    }

    /** Creates the default probability density test expected values */
    @Override
    public double[] makeDensityTestValues() {
        return new double[] {0.00240506434076, 0.0190372444310, 0.0417464784322, 0.0736683145538, 0.125355951380,
                0.00240506434076, 0.0190372444310, 0.0417464784322, 0.0736683145538, 0.125355951380};
    }

    // --------------------- Override tolerance  --------------
    protected double defaultTolerance = NormalDistribution.DEFAULT_INVERSE_ABSOLUTE_ACCURACY;
    @Override
    public void setUp() {
        super.setUp();
        setTolerance(defaultTolerance);
    }

    //---------------------------- Additional test cases -------------------------

    private void verifyQuantiles() {
        NormalDistribution distribution = (NormalDistribution) getDistribution();
        double mu = distribution.getMean();
        double sigma = distribution.getStandardDeviation();
        setCumulativeTestPoints( new double[] {mu - 2 *sigma, mu - sigma,
                mu, mu + sigma, mu + 2 * sigma,  mu + 3 * sigma, mu + 4 * sigma,
                mu + 5 * sigma});
        // Quantiles computed using R (same as Mathematica)
        setCumulativeTestValues(new double[] {0.02275013194817921, 0.158655253931457, 0.5, 0.841344746068543,
                0.977249868051821, 0.99865010196837, 0.999968328758167,  0.999999713348428});
        verifyCumulativeProbabilities();
    }

    @Test
    public void testQuantiles() {
        setDensityTestValues(new double[] {0.0385649760808, 0.172836231799, 0.284958771715, 0.172836231799, 0.0385649760808,
                0.00316560600853, 9.55930184035e-05, 1.06194251052e-06});
        verifyQuantiles();
        verifyDensities();

        setDistribution(new NormalDistribution(0, 1));
        setDensityTestValues(new double[] {0.0539909665132, 0.241970724519, 0.398942280401, 0.241970724519, 0.0539909665132,
                0.00443184841194, 0.000133830225765, 1.48671951473e-06});
        verifyQuantiles();
        verifyDensities();

        setDistribution(new NormalDistribution(0, 0.1));
        setDensityTestValues(new double[] {0.539909665132, 2.41970724519, 3.98942280401, 2.41970724519,
                0.539909665132, 0.0443184841194, 0.00133830225765, 1.48671951473e-05});
        verifyQuantiles();
        verifyDensities();
    }

    @Test
    public void testInverseCumulativeProbabilityExtremes() {
        setInverseCumulativeTestPoints(new double[] {0, 1});
        setInverseCumulativeTestValues(
                new double[] {Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY});
        verifyInverseCumulativeProbabilities();
    }

    // MATH-1257
    @Test
    public void testCumulativeProbability() {
        final RealDistribution dist = new NormalDistribution(0, 1);
        double x = -10;
        double expected = 7.61985e-24;
        double v = dist.cumulativeProbability(x);
        Assert.assertEquals(1, v / expected, 1e-5);
    }

    @Test
    public void testGetMean() {
        NormalDistribution distribution = (NormalDistribution) getDistribution();
        Assert.assertEquals(2.1, distribution.getMean(), 0);
    }

    @Test
    public void testGetStandardDeviation() {
        NormalDistribution distribution = (NormalDistribution) getDistribution();
        Assert.assertEquals(1.4, distribution.getStandardDeviation(), 0);
    }

    @Test(expected=NotStrictlyPositiveException.class)
    public void testPreconditions() {
        new NormalDistribution(1, 0);
    }

    @Test
    public void testDensity() {
        double [] x = new double[]{-2, -1, 0, 1, 2};
        // R 2.5: print(dnorm(c(-2,-1,0,1,2)), digits=10)
        checkDensity(0, 1, x, new double[]{0.05399096651, 0.24197072452, 0.39894228040, 0.24197072452, 0.05399096651});
        // R 2.5: print(dnorm(c(-2,-1,0,1,2), mean=1.1), digits=10)
        checkDensity(1.1, 1, x, new double[]{0.003266819056,0.043983595980,0.217852177033,0.396952547477,0.266085249899});
    }

    private void checkDensity(double mean, double sd, double[] x, double[] expected) {
        NormalDistribution d = new NormalDistribution(mean, sd);
        for (int i = 0; i < x.length; i++) {
            Assert.assertEquals(expected[i], d.density(x[i]), 1e-9);
        }
    }

    /**
     * Check to make sure top-coding of extreme values works correctly.
     * Verifies fixes for JIRA MATH-167, MATH-414
     */
    @Test
    public void testExtremeValues() {
        NormalDistribution distribution = new NormalDistribution(0, 1);
        for (int i = 0; i < 100; i++) { // make sure no convergence exception
            double lowerTail = distribution.cumulativeProbability(-i);
            double upperTail = distribution.cumulativeProbability(i);
            if (i < 9) { // make sure not top-coded
                // For i = 10, due to bad tail precision in erf (MATH-364), 1 is returned
                // TODO: once MATH-364 is resolved, replace 9 with 30
                Assert.assertTrue(lowerTail > 0.0d);
                Assert.assertTrue(upperTail < 1.0d);
            }
            else { // make sure top coding not reversed
                Assert.assertTrue(lowerTail < 0.00001);
                Assert.assertTrue(upperTail > 0.99999);
            }
        }

        Assert.assertEquals(distribution.cumulativeProbability(Double.MAX_VALUE), 1, 0);
        Assert.assertEquals(distribution.cumulativeProbability(-Double.MAX_VALUE), 0, 0);
        Assert.assertEquals(distribution.cumulativeProbability(Double.POSITIVE_INFINITY), 1, 0);
        Assert.assertEquals(distribution.cumulativeProbability(Double.NEGATIVE_INFINITY), 0, 0);
    }

    @Test
    public void testMath280() {
        NormalDistribution normal = new NormalDistribution(0,1);
        double result = normal.inverseCumulativeProbability(0.9986501019683698);
        Assert.assertEquals(3.0, result, defaultTolerance);
        result = normal.inverseCumulativeProbability(0.841344746068543);
        Assert.assertEquals(1.0, result, defaultTolerance);
        result = normal.inverseCumulativeProbability(0.9999683287581673);
        Assert.assertEquals(4.0, result, defaultTolerance);
        result = normal.inverseCumulativeProbability(0.9772498680518209);
        Assert.assertEquals(2.0, result, defaultTolerance);
    }

    @Test
    public void testMoments() {
        final double tol = 1e-9;
        NormalDistribution dist;

        dist = new NormalDistribution(0, 1);
        Assert.assertEquals(dist.getNumericalMean(), 0, tol);
        Assert.assertEquals(dist.getNumericalVariance(), 1, tol);

        dist = new NormalDistribution(2.2, 1.4);
        Assert.assertEquals(dist.getNumericalMean(), 2.2, tol);
        Assert.assertEquals(dist.getNumericalVariance(), 1.4 * 1.4, tol);

        dist = new NormalDistribution(-2000.9, 10.4);
        Assert.assertEquals(dist.getNumericalMean(), -2000.9, tol);
        Assert.assertEquals(dist.getNumericalVariance(), 10.4 * 10.4, tol);
    }

    /**
     * Survival function values. The body values for N(2.1, 1.4) and the points
     * 14.5 and 13.9 are from the Commons Statistics test resource
     * test.normal.1.properties; the others were computed with mpmath at 50 digits,
     * evaluating 0.5 * erfc((x - mean) / (sd * sqrt(2))) at the exact double arguments.
     */
    @Test
    public void testSurvivalProbability() {
        final NormalDistribution dist = new NormalDistribution(2.1, 1.4);
        final double[] x = {-2.226325228634938, -0.643949578356075, 0.305827808237559,
                            6.42632522863494, 4.40279507773206, 3.89417219176244,
                            -5, 14.5, 13.9, 30, 50};
        final double[] sf = {0.99899999999999999911182, 0.97499999999999997779554,
                             0.90000000000000002220446, 0.00099999999999999806925,
                             0.05000000000000011379786, 0.10000000000000008881784,
                             0.99999980257976868645, 4.10456525339190342717686865166e-19,
                             1.74955280069751640746342569694e-17, 1.1501740856716854452e-88,
                             7.4131925923243592106e-257};
        for (int i = 0; i < x.length; i++) {
            // The fork's erfc is accurate to about 1e-13 relative in the far tail.
            SurvivalTestUtils.assertRelative("x=" + x[i], sf[i], dist.survivalProbability(x[i]), 5e-13);
        }
        SurvivalTestUtils.assertSurvivalPlusCumulativeIsOne(dist, x, 1e-15);

        final NormalDistribution std = new NormalDistribution(0, 1);
        final double[] z = {0.5, 3, 8.5, 10, 20, 30, 37};
        final double[] sfz = {0.30853753872598689636, 0.0013498980316300945267,
                              9.4795348222033183542e-18, 7.619853024160526066e-24,
                              2.7536241186062336951e-89, 4.9067139271481870595e-198,
                              5.7255712225245768227e-300};
        for (int i = 0; i < z.length; i++) {
            // The fork's erfc is accurate to about 1e-13 relative in the far tail.
            SurvivalTestUtils.assertRelative("z=" + z[i], sfz[i], std.survivalProbability(z[i]), 5e-13);
            // Symmetry with the lower tail of the cdf.
            Assert.assertEquals(std.cumulativeProbability(-z[i]), std.survivalProbability(z[i]), 0);
        }

        Assert.assertEquals(0, std.survivalProbability(Double.POSITIVE_INFINITY), 0);
        Assert.assertEquals(0, std.survivalProbability(Double.MAX_VALUE), 0);
        Assert.assertEquals(0, std.survivalProbability(40), 0);
        Assert.assertEquals(1, std.survivalProbability(-40), 0);
        Assert.assertEquals(1, std.survivalProbability(Double.NEGATIVE_INFINITY), 0);
        Assert.assertEquals(0.5, std.survivalProbability(0), 0);
    }

    /**
     * Inverse survival values computed with mpmath at 50 digits as the root of
     * 0.5 * erfc(z / sqrt(2)) = p for the exact double p.
     */
    @Test
    public void testInverseSurvivalProbability() {
        final NormalDistribution std = new NormalDistribution(0, 1);
        final double[] p = {0.9, 0.5, 0.1, 1e-3, 1e-10, 1e-20, 1e-100, 1e-300};
        final double[] z = {-1.2815515655446005935, 0.0, 1.2815515655446004353,
                            3.0902323061678135354, 6.3613409024040561991,
                            9.2623400897984075796, 21.273453560965324294,
                            37.047096299361199237};
        for (int i = 0; i < p.length; i++) {
            SurvivalTestUtils.assertRelative("p=" + p[i], z[i], std.inverseSurvivalProbability(p[i]), 1e-15);
        }

        final NormalDistribution dist = new NormalDistribution(2.1, 1.4);
        final double[] p2 = {0.9, 0.1, 1e-20, 1e-100};
        final double[] x2 = {0.30582780823755937176, 3.8941721917624405845,
                             15.067276125717769878, 31.882834985351452211};
        for (int i = 0; i < p2.length; i++) {
            SurvivalTestUtils.assertRelative("p=" + p2[i], x2[i], dist.inverseSurvivalProbability(p2[i]), 1e-15);
        }

        Assert.assertEquals(Double.POSITIVE_INFINITY, dist.inverseSurvivalProbability(0), 0);
        Assert.assertEquals(Double.NEGATIVE_INFINITY, dist.inverseSurvivalProbability(1), 0);
        // The quantile of the subnormal probabilities is still finite.
        Assert.assertTrue(std.inverseSurvivalProbability(Double.MIN_VALUE) < 39);

        // Below the mean p is close to 1 and only determines x to about 1e-13.
        SurvivalTestUtils.assertRoundTrip(dist, new double[] {-3, 0, 2.1, 5, 10, 20, 30, 50},
                                          1e-14, 1e-12);
    }

    /**
     * Quantiles computed with mpmath at 50 digits as the root of
     * 0.5 * erfc(-z / sqrt(2)) = p for the exact double p.
     */
    @Test
    public void testInverseCumulativeProbabilityLowerTail() {
        final NormalDistribution std = new NormalDistribution(0, 1);
        final NormalDistribution dist = new NormalDistribution(2.1, 1.4);
        final double[] p = {1e-300, 1e-100, 1e-20, 1e-10, 1e-4, 0.1, 0.9};
        final double[] z = {-37.047096299361199237, -21.273453560965324294,
                            -9.2623400897984075796, -6.3613409024040561991,
                            -3.7190164854556805523, -1.2815515655446004353,
                            1.2815515655446005935};
        final double[] x = {-49.765934819105675552, -27.682834985351452034,
                            -10.8672761257177697, -6.8058772633656780249,
                            -3.1066230796379523541, 0.30582780823755959317,
                            3.8941721917624408059};
        for (int i = 0; i < p.length; i++) {
            SurvivalTestUtils.assertRelative("p=" + p[i], z[i], std.inverseCumulativeProbability(p[i]), 1e-15);
            SurvivalTestUtils.assertRelative("p=" + p[i], x[i], dist.inverseCumulativeProbability(p[i]), 2e-15);
        }
        Assert.assertEquals(0, std.inverseCumulativeProbability(0.5), 0);
        Assert.assertEquals(Double.NEGATIVE_INFINITY, dist.inverseCumulativeProbability(0), 0);
        Assert.assertEquals(Double.POSITIVE_INFINITY, dist.inverseCumulativeProbability(1), 0);
    }
}
