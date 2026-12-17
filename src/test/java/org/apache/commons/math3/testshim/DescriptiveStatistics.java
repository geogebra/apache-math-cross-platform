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
package org.apache.commons.math3.testshim;

import java.util.Arrays;

import org.apache.commons.math3.stat.descriptive.moment.GeometricMean;
import org.apache.commons.math3.stat.descriptive.moment.Kurtosis;
import org.apache.commons.math3.stat.descriptive.moment.Mean;
import org.apache.commons.math3.stat.descriptive.moment.Skewness;
import org.apache.commons.math3.stat.descriptive.moment.Variance;
import org.apache.commons.math3.stat.descriptive.rank.Max;
import org.apache.commons.math3.stat.descriptive.rank.Min;
import org.apache.commons.math3.stat.descriptive.rank.Percentile;
import org.apache.commons.math3.stat.descriptive.summary.Sum;
import org.apache.commons.math3.stat.descriptive.summary.SumOfSquares;

/**
 * Minimal test-only stand-in for {@code stat.descriptive.DescriptiveStatistics}, which
 * the GWT fork removed. Like the original, it stores all values and evaluates the
 * multi-pass (array based) univariate statistics of the fork on them.
 */
public class DescriptiveStatistics {
    private double[] values = new double[16];
    private int n;

    public void addValue(double v) {
        if (n == values.length) {
            values = Arrays.copyOf(values, 2 * n);
        }
        values[n++] = v;
    }

    public void clear() {
        n = 0;
    }

    public long getN() {
        return n;
    }

    public double[] getValues() {
        return Arrays.copyOf(values, n);
    }

    public double getMean() {
        return new Mean().evaluate(values, 0, n);
    }

    public double getVariance() {
        return new Variance().evaluate(values, 0, n);
    }

    public double getStandardDeviation() {
        if (n == 0) {
            return Double.NaN;
        }
        return n > 1 ? Math.sqrt(getVariance()) : 0.0;
    }

    public double getGeometricMean() {
        return new GeometricMean().evaluate(values, 0, n);
    }

    public double getSkewness() {
        return new Skewness().evaluate(values, 0, n);
    }

    public double getKurtosis() {
        return new Kurtosis().evaluate(values, 0, n);
    }

    public double getMin() {
        return new Min().evaluate(values, 0, n);
    }

    public double getMax() {
        return new Max().evaluate(values, 0, n);
    }

    public double getSum() {
        return new Sum().evaluate(values, 0, n);
    }

    public double getSumsq() {
        return new SumOfSquares().evaluate(values, 0, n);
    }

    public double getPercentile(double p) {
        return new Percentile(p).evaluate(values, 0, n);
    }
}
