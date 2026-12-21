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
import org.apache.commons.math3.TestUtils;
/**
 * Test cases for TDistribution.
 * Extends ContinuousDistributionAbstractTest.  See class javadoc for
 * ContinuousDistributionAbstractTest for details.
 *
 */
public class TDistributionTest extends RealDistributionAbstractTest {

//-------------- Implementations for abstract methods -----------------------

    /** Creates the default continuous distribution instance to use in tests. */
    @Override
    public TDistribution makeDistribution() {
        return new TDistribution(5.0);
    }

    /** Creates the default cumulative probability distribution test input values */
    @Override
    public double[] makeCumulativeTestPoints() {
        // quantiles computed using R version 2.9.2
        return new double[] {-5.89342953136, -3.36492999891, -2.57058183564, -2.01504837333, -1.47588404882,
                5.89342953136, 3.36492999891, 2.57058183564, 2.01504837333, 1.47588404882};
    }

    /** Creates the default cumulative probability density test expected values */
    @Override
    public double[] makeCumulativeTestValues() {
        return new double[] {0.001, 0.01, 0.025, 0.05, 0.1, 0.999,
                0.990, 0.975, 0.950, 0.900};
    }

    /** Creates the default probability density test expected values */
    @Override
    public double[] makeDensityTestValues() {
        return new double[] {0.000756494565517, 0.0109109752919, 0.0303377878006, 0.0637967988952, 0.128289492005,
                0.000756494565517, 0.0109109752919, 0.0303377878006, 0.0637967988952, 0.128289492005};
    }

    // --------------------- Override tolerance  --------------
    @Override
    public void setUp() {
        super.setUp();
        setTolerance(1E-9);
    }

    //---------------------------- Additional test cases -------------------------
    /**
     * @see <a href="http://issues.apache.org/bugzilla/show_bug.cgi?id=27243">
     *      Bug report that prompted this unit test.</a>
     */
    @Test
    public void testCumulativeProbabilityAgainstStackOverflow() {
        TDistribution td = new TDistribution(5.);
        td.cumulativeProbability(.1);
        td.cumulativeProbability(.01);
    }

    @Test
    public void testSmallDf() {
        setDistribution(new TDistribution(1d));
        // quantiles computed using R version 2.9.2
        setCumulativeTestPoints(new double[] {-318.308838986, -31.8205159538, -12.7062047362,
                -6.31375151468, -3.07768353718, 318.308838986, 31.8205159538, 12.7062047362,
                 6.31375151468, 3.07768353718});
        setDensityTestValues(new double[] {3.14158231817e-06, 0.000314055924703, 0.00195946145194,
                0.00778959736375, 0.0303958893917, 3.14158231817e-06, 0.000314055924703,
                0.00195946145194, 0.00778959736375, 0.0303958893917});
        setInverseCumulativeTestValues(getCumulativeTestPoints());
        verifyCumulativeProbabilities();
        verifyInverseCumulativeProbabilities();
        verifyDensities();
    }

    @Test
    public void testInverseCumulativeProbabilityExtremes() {
        setInverseCumulativeTestPoints(new double[] {0, 1});
        setInverseCumulativeTestValues(
                new double[] {Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY});
        verifyInverseCumulativeProbabilities();
    }

    @Test
    public void testCumulativeProbablilityExtremes() {
        TDistribution dist;
        for (int i = 1; i < 11; i++) {
            dist = new TDistribution(i * 5);
            Assert.assertEquals(1,
                dist.cumulativeProbability(Double.POSITIVE_INFINITY), Double.MIN_VALUE);
            Assert.assertEquals(0,
                dist.cumulativeProbability(Double.NEGATIVE_INFINITY), Double.MIN_VALUE);
        }
    }

    @Test
    public void testDfAccessors() {
        TDistribution dist = (TDistribution) getDistribution();
        Assert.assertEquals(5d, dist.getDegreesOfFreedom(), Double.MIN_VALUE);
    }

    @Test(expected=NotStrictlyPositiveException.class)
    public void testPreconditions() {
        new TDistribution(0);
    }

    @Test
    public void testMoments() {
        final double tol = 1e-9;
        TDistribution dist;

        dist = new TDistribution(1);
        Assert.assertTrue(Double.isNaN(dist.getNumericalMean()));
        Assert.assertTrue(Double.isNaN(dist.getNumericalVariance()));

        dist = new TDistribution(1.5);
        Assert.assertEquals(dist.getNumericalMean(), 0, tol);
        Assert.assertTrue(Double.isInfinite(dist.getNumericalVariance()));

        dist = new TDistribution(5);
        Assert.assertEquals(dist.getNumericalMean(), 0, tol);
        Assert.assertEquals(dist.getNumericalVariance(), 5d / (5d - 2d), tol);
    }

    /*
     * Adding this test to benchmark against tables published by NIST
     * http://itl.nist.gov/div898/handbook/eda/section3/eda3672.htm
     * Have chosen tabulated results for degrees of freedom 2,10,30,100
     * Have chosen problevels from 0.10 to 0.001
     */
    @Test
    public void nistData(){
        double[] prob = new double[]{ 0.10,0.05,0.025,0.01,0.005,0.001};
        double[] args2 = new double[]{1.886,2.920,4.303,6.965,9.925,22.327};
        double[] args10 = new double[]{1.372,1.812,2.228,2.764,3.169,4.143};
        double[] args30 = new double[]{1.310,1.697,2.042,2.457,2.750,3.385};
        double[] args100= new double[]{1.290,1.660,1.984,2.364,2.626,3.174};
        TestUtils.assertEquals(prob, makeNistResults(args2, 2), 1.0e-4);
        TestUtils.assertEquals(prob, makeNistResults(args10, 10), 1.0e-4);
        TestUtils.assertEquals(prob, makeNistResults(args30, 30), 1.0e-4);
        TestUtils.assertEquals(prob, makeNistResults(args100, 100), 1.0e-4);
        return;
    }
    private double[] makeNistResults(double[] args, int df){
        TDistribution td =  new TDistribution(df);
        double[] res  = new double[ args.length ];
        for( int i = 0 ; i < res.length ; i++){
            res[i] = 1.0 - td.cumulativeProbability(args[i]);
        }
        return res;
    }

    /**
     * Survival values computed with mpmath at 50 digits as
     * 0.5 * I(v / (v + x^2); v / 2, 1 / 2) for x > 0 (1 minus that for x < 0)
     * at the exact double arguments; the values at 4200 and 6400 agree with
     * the Commons Statistics test resource test.t.1.properties.
     */
    @Test
    public void testSurvivalProbability() {
        final TDistribution dist = new TDistribution(5);
        final double[] x = {-2, 0.5, 2.5705818356363137, 10, 100, 4200, 6400, 1e10};
        final double[] sf = {0.94903026058507082188, 0.31914943582046450335,
                             0.025000000000000054884, 0.000085473787871481795353,
                             9.4800071123118136943e-10, 7.261513520181651438e-18,
                             8.8384046807252675539e-19, 9.4901672455623607787e-50};
        for (int i = 0; i < x.length; i++) {
            SurvivalTestUtils.assertRelative("x=" + x[i], sf[i], dist.survivalProbability(x[i]), 1e-13);
        }
        SurvivalTestUtils.assertSurvivalPlusCumulativeIsOne(dist, x, 1e-15);
        SurvivalTestUtils.assertRelative("df=1.5", 3.77085243201624592e-76,
                                         new TDistribution(1.5).survivalProbability(1e50), 1e-13);
        SurvivalTestUtils.assertRelative("df=30", 6.8630225972032013936e-28,
                                         new TDistribution(30).survivalProbability(40), 1e-12);
        Assert.assertEquals(0.5, dist.survivalProbability(0), 0);
        Assert.assertEquals(0, dist.survivalProbability(Double.POSITIVE_INFINITY), 0);
        Assert.assertEquals(1, dist.survivalProbability(Double.NEGATIVE_INFINITY), 0);
    }

    /**
     * Inverse survival values computed with mpmath at 50 digits by bisection
     * on the survival function for the exact double p.
     */
    @Test
    public void testInverseSurvivalProbability() {
        final TDistribution dist = new TDistribution(5);
        final double[] p = {0.9, 0.1, 1e-10, 1e-20, 1e-100};
        final double[] x = {-1.4758840488244812516, 1.4758840488244810353,
                            156.82559270889431634, 15683.925454365775858,
                            1.5683925590993378027e+20};
        for (int i = 0; i < p.length; i++) {
            // The root search stops within the solver absolute accuracy (1e-9).
            Assert.assertEquals("p=" + p[i], x[i], dist.inverseSurvivalProbability(p[i]),
                                1e-13 * Math.abs(x[i]) + 1e-9);
        }
        Assert.assertEquals(Double.POSITIVE_INFINITY, dist.inverseSurvivalProbability(0), 0);
        Assert.assertEquals(Double.NEGATIVE_INFINITY, dist.inverseSurvivalProbability(1), 0);
        SurvivalTestUtils.assertRoundTrip(dist, new double[] {0, 1, 10, 100, 4200, 1e10}, 1e-13, 1e-9);
        // No finite variance: the bracket is found by doubling.
        SurvivalTestUtils.assertRoundTrip(new TDistribution(1.5), new double[] {0.5, 10, 1e10, 1e50},
                                          1e-13, 1e-9);
    }

    /**
     * Survival values where x * x overflows (|x| > 1.34e154). Reference values
     * computed with mpmath (50 and 80 digits, agreeing) as
     * 0.5 * I(v / (v + x^2); v / 2, 1 / 2) with a continued fraction, with
     * v / (v + x^2) and x^2 / (v + x^2) evaluated separately at the exact
     * double arguments; for v = 1 they equal atan(1 / x) / pi.
     */
    @Test
    public void testSurvivalProbabilitySquareOverflow() {
        final double[][] vx = {{1, 1e160}, {1, 1e300}, {0.5, 1e200}, {1.5, 1e160}, {1e-3, 1e300},
                               {1, Double.MAX_VALUE}};
        final double[] sf = {3.1830988618379066946e-161, 3.1830988618379065482e-301,
                             3.2070097541422290519e-101, 3.7708524320162463146e-241,
                             0.2495566532717523749, 1.7706575166298882493e-309};
        for (int i = 0; i < sf.length; i++) {
            final TDistribution dist = new TDistribution(vx[i][0]);
            // the last value is subnormal: 1 ulp is about 3e-15 relative
            SurvivalTestUtils.assertRelative("v=" + vx[i][0] + " x=" + vx[i][1], sf[i],
                                             dist.survivalProbability(vx[i][1]), 1e-12);
            Assert.assertEquals(1, dist.survivalProbability(-vx[i][1]), 1e-15);
        }
        // Underflow
        Assert.assertEquals(0, new TDistribution(3).survivalProbability(1e200), 0);
    }

    /**
     * Inverse survival values beyond 1.34e154. Reference values computed with
     * mpmath (50 and 80 digits, agreeing) by a root search on the logarithm of
     * the survival function above; for v = 1 they equal cot(pi p).
     */
    @Test
    public void testInverseSurvivalProbabilitySquareOverflow() {
        final double[][] vp = {{1, 1e-200}, {0.5, 1e-100}, {1.5, 1e-250}, {1, 1e-300}};
        final double[] x = {3.1830988618379067724e+199, 1.0284911563163399707e+199,
                            2.4226631011346149056e+166, 3.1830988618379066356e+299};
        for (int i = 0; i < x.length; i++) {
            final TDistribution dist = new TDistribution(vp[i][0]);
            SurvivalTestUtils.assertRelative("v=" + vp[i][0] + " p=" + vp[i][1], x[i],
                                             dist.inverseSurvivalProbability(vp[i][1]), 1e-12);
        }
    }
}
