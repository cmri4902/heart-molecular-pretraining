import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from rdkit import Chem
import prepare_recovery as p

class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name); (self.root/'records').mkdir()
    def tearDown(self): self.tmp.cleanup()
    def row(self,s):
        s=p.canonical(s); m=Chem.MolFromSmiles(s)
        return dict(structure_id=p.digest(s),smiles=s,connectivity=Chem.MolToSmiles(m,isomericSmiles=False),heavy_atoms=m.GetNumHeavyAtoms(),total_atoms=Chem.AddHs(m).GetNumAtoms())
    def test_identity(self):
        self.assertNotEqual(self.row('C/C=C/C')['structure_id'], self.row('C/C=C\\C')['structure_id'])
    def test_rmsd(self):
        a=np.array([[0,0,0],[1,0,0],[0,2,0],[0,0,3]])
        b=a@np.array([[0,1,0],[-1,0,0],[0,0,1]])+10
        self.assertLess(p.aligned_rmsd(a,b),1e-8)
        self.assertGreater(p.aligned_rmsd(a,a*np.array([-1,1,1])),0.1)
    def test_generation_and_qc(self):
        r=self.row('CCCCCCCC(=O)OCCCCCCCC'); result=p.generate((r,str(self.root),p.POLICY)); self.assertGreater(result['n_valid_3d'],1); self.assertLessEqual(result['n_valid_3d'],10)
        p.read_record(self.root/'records'/f"{r['structure_id']}.npz",r,True)
    def test_zero_budget(self):
        r=self.row('CCCCCCCC');
        with patch.object(p.AllChem,'EmbedMolecule',return_value=-1):
            result=p.generate((r,str(self.root),p.POLICY))
        self.assertEqual(result['n_valid_3d'],0); self.assertEqual(len(result['attempts']),50)
        p.read_record(self.root/'records'/f"{r['structure_id']}.npz",r,True)
    def test_views(self):
        a,b=self.row('CCCCCC'),self.row('CCCCCCC'); ids=[a['structure_id'],b['structure_id']]
        rows=[dict(sample_id='s',primary_structure_id=ids[0],secondary_structure_id=ids[1],anhydride='A6',alcohol='T1',aldehyde='TT3',n_products=2,target_log2=2.,target_raw=4.),dict(sample_id='t',primary_structure_id=ids[0],secondary_structure_id='',anhydride='A1',alcohol='T1',aldehyde='TT8',n_products=1,target_log2=1.,target_raw=2.)]
        products=[dict(sample_id='s',role='primary',structure_id=ids[0]),dict(sample_id='s',role='secondary',structure_id=ids[1]),dict(sample_id='t',role='primary',structure_id=ids[0])]
        p.finalize(self.root,rows,products,dict(zip(ids,[a,b])),{})
        self.assertEqual(len(p.csvread(self.root/'primary_only.csv')),2); self.assertEqual(len(p.csvread(self.root/'all_products.csv')),3)
        self.assertEqual(sum(float(r['product_loss_weight']) for r in p.csvread(self.root/'all_products.csv') if r['sample_id']=='s'),1.)
if __name__=='__main__': unittest.main()
