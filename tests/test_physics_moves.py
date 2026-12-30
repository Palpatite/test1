"""Geometry and per-family limits for field-driven paired proposals."""
import unittest
import numpy as np
from scipy.ndimage import label

from optimization.pixel_topology import PixelTopology
from optimization.spatial_dbs import SpatialExplorer


class PhysicsMovesTests(unittest.TestCase):
    def setUp(self):
        mask = np.zeros((41, 33), bool)
        mask[20, :5] = mask[14:21, 4] = mask[14, 4:9] = True
        mask[14:20, 8] = mask[19, 8:15] = mask[20, 19:] = True
        mask |= mask[::-1]
        self.base = mask
        self.topo = PixelTopology(mask.shape, (660,), (692,), False,
                                  allow_islands=False, forbid_diagonal=True)
        self.topo.validate(mask)
        self.allowed = set(np.ndindex(mask.shape)) - {(20, 0), (20, 32), (25, 5)}
        self.maps = {k: np.zeros(mask.shape) for k in ('loss', 'p1', 'p2', 'exploration', 'coupling')}
        self.maps['loss'][16:19, 4] = 1
        self.maps['p1'][:, :15] = mask[:, :15]
        self.maps['p2'][:, 19:] = mask[:, 19:]
        self.maps['coupling'][19:22, 15:19] = 2
        self.maps['exploration'][2:6, 15:18] = 1

    def batch(self, mode):
        from optimization.physics_moves import proposals
        space = SpatialExplorer(self.topo, self.allowed, np.random.default_rng(17))
        return list(proposals(self.base, space, mode, self.maps))

    def test_legal_distinct_and_bounded(self):
        original = self.base.copy()
        for mode in ('none', 'ud'):
            batch = self.batch(mode)
            self.assertEqual([k for k, _ in batch],
                             ['widen']*2 + ['couple']*2 + ['remote','parallel'] + ['shortcut', 'random'])
            self.assertEqual(len({m.tobytes() for _, m in batch}), 8)
            for name, mask in batch:
                self.assertEqual(mask.shape, original.shape)
                self.topo.validate(mask)
                self.assertTrue(set(map(tuple, np.argwhere(mask != original))) <= self.allowed)
                if mode == 'ud':
                    np.testing.assert_array_equal(mask, mask[::-1])
                added = mask & ~original
                self.assertTrue(added.any())
                if name == 'widen':
                    self.assertTrue(added[16:19, 3:6].any())
                    self.assertTrue((original[:, :15] & ~mask[:, :15]).any()
                                    or added[18:23, 13:16].any())
                if name == 'couple':
                    self.assertTrue((added & (self.maps['coupling'] == 2)).any())
                if name == 'remote':
                    labs, _ = label(mask)
                    for col in (0, 32):
                        self.assertTrue((labs[:9] == labs[20, col]).any())
                if name == 'shortcut':
                    self.assertTrue(added[16:20, 5:8].all(axis=1).any())
                    self.assertTrue((original[14:19, 4:9] & ~mask[14:19, 4:9]).any())
                if name == 'random':
                    self.assertTrue((original & ~mask).any())
        np.testing.assert_array_equal(original, self.base)

    def test_locks_can_disable_all_moves(self):
        self.allowed = {(15, 5)}
        self.assertEqual(self.batch('ud'), [])

    def test_remote_routes_around_an_input_arm(self):
        base = np.zeros((27,30),bool)
        base[13,:4] = base[13,26:] = True
        base[24,3:22] = base[3:25,21] = base[13:25,3] = True
        topology = PixelTopology(base.shape, (390,), (419,), False, allow_islands=False)
        space = SpatialExplorer(topology,list(np.ndindex(base.shape)),np.random.default_rng(4))
        fields = {k:np.zeros(base.shape) for k in self.maps}
        fields['exploration'][9:15,9:15] = 1.
        from optimization.physics_moves import proposals
        remote = [m for k,m in proposals(base,space,'none',fields) if k == 'remote']
        self.assertTrue(remote)
        for mask in remote:
            topology.validate(mask)
            self.assertTrue(mask[:3,21].any() or mask[25:,21].any())

    def test_inaccessible_corner_does_not_starve_second_sector(self):
        base = np.zeros((36,35),bool)
        base[17,:4] = base[17,30:] = True
        base[:18,3] = base[:18,25] = base[17,:26] = True
        topology = PixelTopology(base.shape, (595,), (629,), False, allow_islands=False)
        space = SpatialExplorer(topology,list(np.ndindex(base.shape)),np.random.default_rng(4))
        fields = {k:np.zeros(base.shape) for k in self.maps}
        fields['exploration'][:8,10:19] = 1.
        from optimization.physics_moves import proposals
        remote = [m for k,m in proposals(base,space,'none',fields) if k in ('remote','parallel')]
        self.assertEqual(len(remote),2)
        self.assertTrue(all(m[22:].any() for m in remote))

    def test_slotted_finger_across_single_gap(self):
        from optimization.physics_maps import maps
        from optimization.physics_moves import proposals
        for vertical in (True,False):
            base = np.ones((23,23),bool)
            base[:,11] = False
            if not vertical:
                base = base.T.copy()
            pins = (253,275) if vertical else (11,517)
            topo = PixelTopology(base.shape, (pins[0],), (pins[1],), False,
                                 allow_islands=False, forbid_diagonal=True)
            locked = {(0,0),(22,22),(11,10),(11,11),(11,12)}
            space = SpatialExplorer(topo,set(np.ndindex(base.shape))-locked,np.random.default_rng(17))
            fields = maps(None, (), None, None, base=base, topology=topo)
            for mode in (('none','ud') if vertical else ('none',)):
                fingers = [m for k,m in proposals(base,space,mode,fields) if k=='interdigitate']
                self.assertTrue(fingers)
                for mask in fingers:
                    topo.validate(mask)
                    self.assertTrue((mask & ~base).any() and (base & ~mask).any())
                    self.assertTrue(all(mask[p] == base[p] for p in locked))
                    if mode=='ud':
                        np.testing.assert_array_equal(mask,mask[::-1])
                    labs,_ = label(mask if vertical else mask.T)
                    # The new groove must still face metal belonging to the other port.
                    self.assertGreater(np.count_nonzero(labs[:,:-2]*labs[:,2:] == 2) +
                                       np.count_nonzero(labs[:-2]*labs[2:] == 2), 23)
                    self.assertTrue((labs[:,13:] == labs[11,0]).any() or
                                    (labs[:,:10] == labs[11,-1]).any())

    def test_parallel_segment_and_tip_coexist(self):
        for mode in ('none','ud'):
            batch = dict(self.batch(mode))
            self.assertIn('remote',batch)
            self.assertIn('parallel',batch)
            mask = batch['parallel']
            labs,_ = label(mask)
            left = (labs == labs[20,0]) & ~self.base
            right = (labs == labs[20,-1]) & ~self.base
            longest = 0
            for a,b,m in ((left,right,mask),(left.T,right.T,mask.T)):
                pairs = ((a[:,:-2] & b[:,2:]) | (b[:,:-2] & a[:,2:])) & ~m[:,1:-1]
                for row in pairs.T:
                    edges = np.flatnonzero(np.diff(np.r_[False,row,False]))
                    longest = max(longest, int((edges[1::2]-edges[::2]).max(initial=0)))
            self.assertGreaterEqual(longest,6)

    def test_macro_proposals_pair_new_coupling_with_old_branch_cuts(self):
        from optimization.physics_moves import _facing, macro_proposals
        base = self.base.copy()
        # Add two dead-end parasitic stubs on P1 and P2 away from the coupling gap.
        base[6:14, 4] = True
        base[12:20, 26] = True
        base |= base[::-1]
        self.topo.validate(base)
        space = SpatialExplorer(self.topo, self.allowed, np.random.default_rng(17))
        batch = list(macro_proposals(base, space, 'none', self.maps))
        self.assertGreaterEqual(len(batch), 4)
        before_facing = _facing(base, self.topo)
        for name, mask in batch:
            self.topo.validate(mask)
            self.assertGreaterEqual(int(np.count_nonzero(mask != base)), 6, name)
        coupled_rebuilds = [
            (name, mask) for name, mask in batch
            if name in ('parallel_trim', 'remote_trim', 'interdigitate_trim')
        ]
        self.assertTrue(coupled_rebuilds)
        for name, mask in coupled_rebuilds:
            removed = int(np.count_nonzero(base & ~mask))
            added = int(np.count_nonzero(mask & ~base))
            self.assertGreaterEqual(removed, 6, name)
            self.assertGreaterEqual(added, 6, name)
            if name.startswith(('parallel', 'interdigitate')):
                self.assertGreater(_facing(mask, self.topo), before_facing)
