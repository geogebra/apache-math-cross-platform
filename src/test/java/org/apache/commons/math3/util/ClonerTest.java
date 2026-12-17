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
package org.apache.commons.math3.util;

import org.apache.commons.math3.fitting.WeightedObservedPoint;
import org.apache.commons.math3.ode.EquationsMapper;
import org.junit.Assert;
import org.junit.Test;

/**
 * Tests for the fork's {@link Cloner}, which replaces array {@code clone()}.
 */
public class ClonerTest {

    @Test
    public void testClone2() {
        final double[][] original = { { 1, 2 }, { 3, 4 } };
        final double[][] copy = Cloner.clone2(original);
        Assert.assertNotSame(original, copy);
        Assert.assertEquals(2, copy.length);
        for (int i = 0; i < original.length; i++) {
            Assert.assertNotSame(original[i], copy[i]);
            Assert.assertArrayEquals(original[i], copy[i], 0);
        }
        copy[0][0] = 10;
        Assert.assertEquals(1, original[0][0], 0);
    }

    @Test
    public void testClone2Empty() {
        // array.clone() accepts an empty outer array
        Assert.assertEquals(0, Cloner.clone2(new double[0][]).length);
        final double[][] emptyRows = Cloner.clone2(new double[3][0]);
        Assert.assertEquals(3, emptyRows.length);
        for (double[] row : emptyRows) {
            Assert.assertEquals(0, row.length);
        }
    }

    @Test
    public void testClone2JaggedAndNullRows() {
        final double[][] original = { null, { 1 }, { 2, 3, 4 }, null, {} };
        final double[][] copy = Cloner.clone2(original);
        Assert.assertEquals(original.length, copy.length);
        for (int i = 0; i < original.length; i++) {
            if (original[i] == null) {
                Assert.assertNull(copy[i]);
            } else {
                Assert.assertNotSame(original[i], copy[i]);
                Assert.assertArrayEquals(original[i], copy[i], 0);
            }
        }
    }

    @Test
    public void testCloneObjectArraysWithNullElements() {
        final WeightedObservedPoint[] points = { null, new WeightedObservedPoint(1, 2, 3) };
        final WeightedObservedPoint[] pointsCopy = Cloner.clone(points);
        Assert.assertEquals(2, pointsCopy.length);
        Assert.assertNull(pointsCopy[0]);
        Assert.assertEquals(1, pointsCopy[1].getWeight(), 0);
        Assert.assertEquals(2, pointsCopy[1].getX(), 0);
        Assert.assertEquals(3, pointsCopy[1].getY(), 0);

        final EquationsMapper[] mappers = { new EquationsMapper(1, 2), null };
        final EquationsMapper[] mappersCopy = Cloner.clone(mappers);
        Assert.assertEquals(2, mappersCopy.length);
        Assert.assertEquals(1, mappersCopy[0].getFirstIndex());
        Assert.assertEquals(2, mappersCopy[0].getDimension());
        Assert.assertNull(mappersCopy[1]);
    }

    @Test
    public void testClonePrimitiveAndBoxedArrays() {
        Assert.assertArrayEquals(new double[] { 1, 2 }, Cloner.clone(new double[] { 1, 2 }), 0);
        Assert.assertEquals(0, Cloner.clone(new double[0]).length);
        Assert.assertArrayEquals(new int[] { 1, 2 }, Cloner.clone(new int[] { 1, 2 }));
        Assert.assertArrayEquals(new Integer[] { 1, null }, Cloner.clone(new Integer[] { 1, null }));
    }
}
