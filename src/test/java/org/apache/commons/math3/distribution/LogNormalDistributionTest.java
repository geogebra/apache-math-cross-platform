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
 * Test cases for {@link LogNormalDistribution}. Extends
 * {@link RealDistributionAbstractTest}. See class javadoc of that class
 * for details.
 *
 * @since 3.0
 */
public class LogNormalDistributionTest extends RealDistributionAbstractTest {

    //-------------- Implementations for abstract methods -----------------------

    /** Creates the default real distribution instance to use in tests. */
    @Override
    public LogNormalDistribution makeDistribution() {
        return new LogNormalDistribution(2.1, 1.4);
    }

    /** Creates the default cumulative probability distribution test input values */
    @Override
    public double[] makeCumulativeTestPoints() {
        // quantiles computed using R
        return new double[] { -2.226325228634938, -1.156887023657177,
                              -0.643949578356075, -0.2027950777320613,
                              0.305827808237559, 6.42632522863494,
                              5.35688702365718, 4.843949578356074,
                              4.40279507773206, 3.89417219176244 };
    }

    /** Creates the default cumulative probability density test expected values */
    @Override
    public double[] makeCumulativeTestValues() {
        return new double[] { 0, 0, 0, 0, 0.00948199951485, 0.432056525076,
                              0.381648158697, 0.354555726206, 0.329513316888,
                              0.298422824228 };
    }

    /** Creates the default probability density test expected values */
    @Override
    public double[] makeDensityTestValues() {
        return new double[] { 0, 0, 0, 0, 0.0594218160072, 0.0436977691036,
                              0.0508364857798, 0.054873528325, 0.0587182664085,
                              0.0636229042785 };
    }

    /**
     * Creates the default inverse cumulative probability distribution test
     * input values.
     */
    @Override
    public double[] makeInverseCumulativeTestPoints() {
        // Exclude the test points less than zero, as they have cumulative
        // probability of zero, meaning the inverse returns zero, and not the
        // points less than zero.
        double[] points = makeCumulativeTestValues();
        double[] points2 = new double[points.length - 4];
        System.arraycopy(points, 4, points2, 0, points2.length - 4);
        return points2;
        //return Arrays.copyOfRange(points, 4, points.length - 4);
    }

    /**
     * Creates the default inverse cumulative probability test expected
     * values.
     */
    @Override
    public double[] makeInverseCumulativeTestValues() {
        // Exclude the test points less than zero, as they have cumulative
        // probability of zero, meaning the inverse returns zero, and not the
        // points less than zero.
        double[] points = makeCumulativeTestPoints();
        double[] points2 = new double[points.length - 4];
        System.arraycopy(points, 4, points2, 0, points2.length - 4);
        return points2;
        //return Arrays.copyOfRange(points, 1, points.length - 4);
    }

    // --------------------- Override tolerance  --------------
    @Override
    public void setUp() {
        super.setUp();
        setTolerance(LogNormalDistribution.DEFAULT_INVERSE_ABSOLUTE_ACCURACY);
    }

    //---------------------------- Additional test cases -------------------------

    private void verifyQuantiles() {
        LogNormalDistribution distribution = (LogNormalDistribution)getDistribution();
        double mu = distribution.getScale();
        double sigma = distribution.getShape();
        setCumulativeTestPoints( new double[] { mu - 2 *sigma, mu - sigma,
                                                mu, mu + sigma, mu + 2 * sigma,
                                                mu + 3 * sigma,mu + 4 * sigma,
                                                mu + 5 * sigma });
        verifyCumulativeProbabilities();
    }

    @Test
    public void testQuantiles() {
        setCumulativeTestValues(new double[] {0, 0.0396495152787,
                                              0.16601209243, 0.272533253269,
                                              0.357618409638, 0.426488363093,
                                              0.483255136841, 0.530823013877});
        setDensityTestValues(new double[] {0, 0.0873055825147, 0.0847676303432,
                                           0.0677935186237, 0.0544105523058,
                                           0.0444614628804, 0.0369750288945,
                                           0.0312206409653});
        verifyQuantiles();
        verifyDensities();

        setDistribution(new LogNormalDistribution(0, 1));
        setCumulativeTestValues(new double[] {0, 0, 0, 0.5, 0.755891404214,
                                              0.864031392359, 0.917171480998,
                                              0.946239689548});
        setDensityTestValues(new double[] {0, 0, 0, 0.398942280401,
                                           0.156874019279, 0.07272825614,
                                           0.0381534565119, 0.0218507148303});
        verifyQuantiles();
        verifyDensities();

        setDistribution(new LogNormalDistribution(0, 0.1));
        setCumulativeTestValues(new double[] {0, 0, 0, 1.28417563064e-117,
                                              1.39679883412e-58,
                                              1.09839325447e-33,
                                              2.52587961726e-20,
                                              2.0824223487e-12});
        setDensityTestValues(new double[] {0, 0, 0, 2.96247992535e-114,
                                           1.1283370232e-55, 4.43812313223e-31,
                                           5.85346445002e-18,
                                           2.9446618076e-10});
        verifyQuantiles();
        verifyDensities();
    }

    @Test
    public void testInverseCumulativeProbabilityExtremes() {
        setInverseCumulativeTestPoints(new double[] {0, 1});
        setInverseCumulativeTestValues(
                new double[] {0, Double.POSITIVE_INFINITY});
        verifyInverseCumulativeProbabilities();
    }

    @Test
    public void testGetScale() {
        LogNormalDistribution distribution = (LogNormalDistribution)getDistribution();
        Assert.assertEquals(2.1, distribution.getScale(), 0);
    }

    @Test
    public void testGetShape() {
        LogNormalDistribution distribution = (LogNormalDistribution)getDistribution();
        Assert.assertEquals(1.4, distribution.getShape(), 0);
    }

    @Test(expected=NotStrictlyPositiveException.class)
    public void testPreconditions() {
        new LogNormalDistribution(1, 0);
    }

    @Test
    public void testDensity() {
        double [] x = new double[]{-2, -1, 0, 1, 2};
        // R 2.13: print(dlnorm(c(-2,-1,0,1,2)), digits=10)
        checkDensity(0, 1, x, new double[] { 0.0000000000, 0.0000000000,
                                             0.0000000000, 0.3989422804,
                                             0.1568740193 });
        // R 2.13: print(dlnorm(c(-2,-1,0,1,2), mean=1.1), digits=10)
        checkDensity(1.1, 1, x, new double[] { 0.0000000000, 0.0000000000,
                                               0.0000000000, 0.2178521770,
                                               0.1836267118});
    }

    private void checkDensity(double scale, double shape, double[] x,
        double[] expected) {
        LogNormalDistribution d = new LogNormalDistribution(scale, shape);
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
        LogNormalDistribution d = new LogNormalDistribution(0, 1);
        for (int i = 0; i < 1e5; i++) { // make sure no convergence exception
            double upperTail = d.cumulativeProbability(i);
            if (i <= 72) { // make sure not top-coded
                Assert.assertTrue(upperTail < 1.0d);
            }
            else { // make sure top coding not reversed
                Assert.assertTrue(upperTail > 0.99999);
            }
        }

        Assert.assertEquals(d.cumulativeProbability(Double.MAX_VALUE), 1, 0);
        Assert.assertEquals(d.cumulativeProbability(-Double.MAX_VALUE), 0, 0);
        Assert.assertEquals(d.cumulativeProbability(Double.POSITIVE_INFINITY), 1, 0);
        Assert.assertEquals(d.cumulativeProbability(Double.NEGATIVE_INFINITY), 0, 0);
    }

    @Test
    public void testMeanVariance() {
        final double tol = 1e-9;
        LogNormalDistribution dist;

        dist = new LogNormalDistribution(0, 1);
        Assert.assertEquals(dist.getNumericalMean(), 1.6487212707001282, tol);
        Assert.assertEquals(dist.getNumericalVariance(),
                            4.670774270471604, tol);

        dist = new LogNormalDistribution(2.2, 1.4);
        Assert.assertEquals(dist.getNumericalMean(), 24.046753552064498, tol);
        Assert.assertEquals(dist.getNumericalVariance(),
                            3526.913651880464, tol);

        dist = new LogNormalDistribution(-2000.9, 10.4);
        Assert.assertEquals(dist.getNumericalMean(), 0.0, tol);
        Assert.assertEquals(dist.getNumericalVariance(), 0.0, tol);
    }

    @Test
    public void testTinyVariance() {
        LogNormalDistribution dist = new LogNormalDistribution(0, 1e-9);
        double t = dist.getNumericalVariance();
        Assert.assertEquals(1e-18, t, 1e-20);
    }

    /**
     * Survival values computed with mpmath at 50 digits as
     * 0.5 * erfc((log(x) - 0.3) / (0.8 * sqrt(2))) at the exact double arguments.
     */
    @Test
    public void testSurvivalProbability() {
        final LogNormalDistribution dist = new LogNormalDistribution(0.3, 0.8);
        final double[] x = {0.5, 1, 5, 100, 1e5, 1e10};
        final double[] sf = {0.89277726276516623515, 0.64616976667272378147,
                             0.050836405587409325315, 3.6941500447442902765e-8,
                             6.2079249386564026705e-45, 8.211956872589457596e-178};
        for (int i = 0; i < x.length; i++) {
            SurvivalTestUtils.assertRelative("x=" + x[i], sf[i], dist.survivalProbability(x[i]), 5e-13);
        }
        SurvivalTestUtils.assertSurvivalPlusCumulativeIsOne(dist, x, 1e-15);
        Assert.assertEquals(1, dist.survivalProbability(0), 0);
        Assert.assertEquals(1, dist.survivalProbability(-1), 0);
        Assert.assertEquals(0, dist.survivalProbability(Double.POSITIVE_INFINITY), 0);
    }

    /**
     * Inverse survival values computed with mpmath at 50 digits as
     * exp(0.3 + 0.8 * z) with 0.5 * erfc(z / sqrt(2)) = p.
     */
    @Test
    public void testInverseSurvivalProbability() {
        final LogNormalDistribution dist = new LogNormalDistribution(0.3, 0.8);
        final double[] p = {0.9, 0.1, 1e-20, 1e-100};
        final double[] x = {0.48420773856681660993, 3.763093100873834093,
                            2230.2569272672483711, 33223328.366336767532};
        for (int i = 0; i < p.length; i++) {
            SurvivalTestUtils.assertRelative("p=" + p[i], x[i], dist.inverseSurvivalProbability(p[i]), 1e-14);
        }
        Assert.assertEquals(Double.POSITIVE_INFINITY, dist.inverseSurvivalProbability(0), 0);
        Assert.assertEquals(0, dist.inverseSurvivalProbability(1), 0);
        SurvivalTestUtils.assertRoundTrip(dist, new double[] {1, 5, 100, 1e5, 1e10}, 1e-13, 0);
    }

    /**
     * Values computed with mpmath at 50 digits as
     * 0.5 * erfc((0.3 - log(x)) / (0.8 * sqrt(2))) at the exact double arguments.
     */
    @Test
    public void testCumulativeProbabilityLowerTail() {
        final LogNormalDistribution dist = new LogNormalDistribution(0.3, 0.8);
        final double[] x = {1e-10, 1e-5, 0.01, 0.5, 1, 5};
        final double[] cdf = {3.3740886152168569559e-187, 1.2106585723027205177e-49,
                              4.3537367044280496321e-10, 0.10722273723483376485,
                              0.35383023332727621853, 0.94916359441259067468};
        for (int i = 0; i < x.length; i++) {
            SurvivalTestUtils.assertRelative("x=" + x[i], cdf[i], dist.cumulativeProbability(x[i]), 5e-13);
        }
    }

    /**
     * Quantiles computed with mpmath at 50 digits as
     * exp(0.3 + 0.8 * z) with 0.5 * erfc(-z / sqrt(2)) = p.
     */
    @Test
    public void testInverseCumulativeProbabilityLowerTail() {
        final LogNormalDistribution dist = new LogNormalDistribution(0.3, 0.8);
        final double[] p = {1e-300, 1e-100, 1e-20, 1e-10, 1e-4, 0.1, 0.3, 0.9};
        final double[] x = {1.8147163407843276934e-13, 5.4844559229554919649e-8,
                            0.00081699950266410142088, 0.0083201689162331264101,
                            0.068892139826382710181, 0.4842077385668166712,
                            0.88734589675679006603, 3.7630931008738345692};
        for (int i = 0; i < p.length; i++) {
            SurvivalTestUtils.assertRelative("p=" + p[i], x[i], dist.inverseCumulativeProbability(p[i]), 1e-14);
        }
        Assert.assertEquals(0, dist.inverseCumulativeProbability(0), 0);
        Assert.assertEquals(Double.POSITIVE_INFINITY, dist.inverseCumulativeProbability(1), 0);
    }
}
