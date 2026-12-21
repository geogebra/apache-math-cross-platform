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

import org.apache.commons.math3.util.Precision;
import org.junit.Assert;
import org.junit.Test;

/**
 * Test cases for LogisticsDistribution.
 */
public class LogisticsDistributionTest extends RealDistributionAbstractTest {

    @Test
    public void testParameters() {
        LogisticDistribution d = makeDistribution();
        Assert.assertEquals(2, d.getLocation(), Precision.EPSILON);
        Assert.assertEquals(5, d.getScale(), Precision.EPSILON);
    }

    @Test
    public void testSupport() {
        LogisticDistribution d = makeDistribution();
        Assert.assertTrue(Double.isInfinite(d.getSupportLowerBound()));
        Assert.assertTrue(Double.isInfinite(d.getSupportUpperBound()));
        Assert.assertTrue(d.isSupportConnected());
    }

    @Override
    public LogisticDistribution makeDistribution() {
        return new LogisticDistribution(2, 5);
    }

    @Override
    public double[] makeCumulativeTestPoints() {
        return new double[] {
            -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5
        };
    }

    @Override
    public double[] makeDensityTestValues() {
        return new double[] {
            0.03173698, 0.03557889, 0.03932239, 0.04278194, 0.04575685, 0.04805215,
            0.04950331, 0.05000000, 0.04950331, 0.04805215, 0.04575685
        };
    }

    @Override
    public double[] makeCumulativeTestValues() {
        return new double[] {
            0.1978161, 0.2314752, 0.2689414, 0.3100255, 0.3543437, 0.4013123,
            0.4501660, 0.5000000, 0.5498340, 0.5986877, 0.6456563
        };
    }

    /** Survival values computed with mpmath at 50 digits as 1 / (1 + exp((x - 1) / 0.5)). */
    @Test
    public void testSurvivalProbability() {
        final LogisticDistribution dist = new LogisticDistribution(1, 0.5);
        final double[] x = {-3, 1, 5, 20, 300};
        final double[] sf = {0.9996646498695335219, 0.5, 0.00033535013046647810388,
                             3.1391327920480295302e-17, 1.9583928814561275212e-260};
        for (int i = 0; i < x.length; i++) {
            SurvivalTestUtils.assertRelative("x=" + x[i], sf[i], dist.survivalProbability(x[i]), 1e-13);
        }
        SurvivalTestUtils.assertSurvivalPlusCumulativeIsOne(dist, x, 1e-15);
        Assert.assertEquals(0, dist.survivalProbability(Double.POSITIVE_INFINITY), 0);
        Assert.assertEquals(1, dist.survivalProbability(Double.NEGATIVE_INFINITY), 0);
    }

    /** Inverse survival values computed with mpmath at 50 digits as 1 - 0.5 log(p / (1 - p)). */
    @Test
    public void testInverseSurvivalProbability() {
        final LogisticDistribution dist = new LogisticDistribution(1, 0.5);
        final double[] p = {0.9, 1e-20, 1e-300};
        final double[] x = {-0.098612288668109814753, 24.025850929940456868, 346.38776394910685259};
        for (int i = 0; i < p.length; i++) {
            SurvivalTestUtils.assertRelative("p=" + p[i], x[i], dist.inverseSurvivalProbability(p[i]), 1e-14);
        }
        Assert.assertEquals(Double.POSITIVE_INFINITY, dist.inverseSurvivalProbability(0), 0);
        Assert.assertEquals(Double.NEGATIVE_INFINITY, dist.inverseSurvivalProbability(1), 0);
        SurvivalTestUtils.assertRoundTrip(dist, new double[] {1, 5, 20, 300}, 1e-14, 0);
    }
}
