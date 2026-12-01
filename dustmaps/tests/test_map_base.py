#!/usr/bin/env python
#
# test_map_base.py
# Tests for the coordinate handling in dustmaps.map_base.DustMap.
#
# dustmaps is free software: you can redistribute it and/or modify
# it under the terms of either:
#
# - The GNU General Public License as published by the Free Software Foundation,
#   either version 2 of the License, or (at your option) any later version, or
# - The 2-Clause BSD License (also known as the Simplified BSD License).
#
# You should have received copies of the GNU General Public License
# and the BSD License along with this program.
#

import unittest

import numpy as np
import astropy.coordinates as coordinates
import astropy.units as units

from dustmaps.map_base import DustMap


class CoordsDustMap(DustMap):
    """A map whose query returns the coordinates it was given, in ICRS."""

    def query(self, coords, **kwargs):
        return coords.icrs


class TestQueryEqu(unittest.TestCase):
    """`DustMap.query_equ` interprets ra and dec in the requested frame."""

    def setUp(self):
        self.map = CoordsDustMap()
        self.ra = np.array([0., 45., 180., 300.])
        self.dec = np.array([-60., 10., 0., 75.])

    def assert_same_position(self, c1, c2):
        sep = c1.separation(c2).to('arcsec').value
        np.testing.assert_array_less(sep, 1.e-6)

    def test_default_frame_is_icrs(self):
        res = self.map.query_equ(self.ra, self.dec)
        expected = coordinates.SkyCoord(self.ra*units.deg, self.dec*units.deg,
                                        frame='icrs')
        self.assert_same_position(res, expected)

    def test_frame_is_used(self):
        for frame in ['icrs', 'fk5', 'fk4', 'fk4noeterms']:
            with self.subTest(frame=frame):
                res = self.map.query_equ(self.ra, self.dec, frame=frame)
                expected = coordinates.SkyCoord(
                    self.ra*units.deg, self.dec*units.deg, frame=frame).icrs
                self.assert_same_position(res, expected)

    def test_frame_is_used_with_distance(self):
        res = self.map.query_equ(self.ra, self.dec, d=2., frame='fk4')
        expected = coordinates.SkyCoord(
            self.ra*units.deg, self.dec*units.deg,
            distance=2.*units.kpc, frame='fk4').icrs
        self.assert_same_position(res, expected)
        np.testing.assert_allclose(res.distance.to('kpc').value, 2., rtol=1.e-6)

        # FK4 and ICRS differ by much more than the tolerance used above
        sep = res.separation(coordinates.SkyCoord(
            self.ra*units.deg, self.dec*units.deg, frame='icrs'))
        self.assertTrue(np.all(sep.to('arcsec').value > 1.))

    def test_invalid_frame(self):
        with self.assertRaises(ValueError):
            self.map.query_equ(self.ra, self.dec, frame='galactic')


if __name__ == '__main__':
    unittest.main()
