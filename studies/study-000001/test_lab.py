import tempfile
import unittest
import numpy as np
import discover as d

class Tests(unittest.TestCase):
    def test_reference(self):
        self.assertTrue(d.verify_reference()["verified"])

    def test_exact_resume(self):
        with tempfile.TemporaryDirectory() as base:
            grid=d.Grid(5)
            root=d.Path(base)
            for m in d.METHODS:
                a=d.open_log(root/'a',{'test':1})
                result,n=d.trial(a,grid,23,m,2048,limit=7)
                self.assertEqual(n,448)
                a.close()
                a=d.open_log(root/'a',{'test':1})
                resumed,n=d.trial(a,grid,23,m,2048)
                self.assertEqual(n,1600)
                b=d.open_log(root/'b',{'test':1})
                whole,n=d.trial(b,grid,23,m,2048)
                self.assertEqual(resumed,whole)
                sql="SELECT * FROM log ORDER BY method,idx"
                self.assertEqual(list(a.execute(sql)),list(b.execute(sql)))
                self.assertEqual(d.trial(a,grid,23,m,2048)[1],0)
                b.close()
                a.close()

    def test_matched_starts_and_scores(self):
        grid=d.Grid(5)
        with tempfile.TemporaryDirectory() as base:
            db=d.open_log(d.Path(base),{'test':2})
            starts=[]
            for m in d.METHODS:
                result,n=d.trial(db,grid,1000,m,4096)
                observations=list(db.execute("SELECT word,transmission_a,share_a1,amplitude FROM log WHERE method=? ORDER BY idx",(m,)))
                starts.append([r[0] for r in observations[:256]])
                self.assertEqual(len(set(r[0] for r in observations)),4096)
                self.assertTrue(all((a[0]^b[0]).bit_count()==1 for a,b in zip(observations[::2],observations[1::2])))
                lookup={k:(a,x) for k,a,x,z in observations if a>=.25}
                scores=[]
                for k,(a,x) in lookup.items():
                    for j in range(25):
                        q=k^(1<<j)
                        if k<q and q in lookup:
                            y=lookup[q][1]
                            scores.append(max(min(x,1-y),min(y,1-x)))
                self.assertEqual(result['qualified_pairs'],sum(x>=.90 for x in scores))
                self.assertAlmostEqual(result['best_routing'],max(scores))
                self.assertTrue(np.allclose(grid.solve(starts[-1]),np.frombuffer(
                     b"".join(row[3] for row in observations[:256]),dtype='<c16').reshape(-1,2,2)))
            self.assertTrue(starts[0]==starts[1]==starts[2])
            db.close()

if __name__ == "__main__":
    unittest.main(verbosity=2)
