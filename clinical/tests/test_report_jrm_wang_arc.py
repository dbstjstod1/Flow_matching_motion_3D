"""CPU controls for the fixed artifact screen and restart-safe reporting."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from clinical.tests.report_jrm_wang_arc import radial_summary, reduction_screen, sha, validate_existing


class WangArcReportTest(unittest.TestCase):
    def test_prespecified_ring_and_offset_controls(self):
        y,x=np.indices((256,256));radius=np.hypot(y-127.5,x-127.5)
        baseline=np.full((256,256),.02)
        ring=.001*np.exp(-.5*((radius-48.49)/.7)**2)
        def score(change):
            return radial_summary(baseline+change,baseline,48.49)['posterior']['ring_peak_change_mu']
        self.assertAlmostEqual(score(.001),0.,places=14)
        old,new=score(ring),score(.25*ring)
        scores={f'{which}_{stage}':{'ring_peak_change_mu':old if which=='old' else new}
                for stage in ('dc','prior') for which in ('old','new')}
        self.assertTrue(reduction_screen(scores,.5,1e-5)['passed'])
        scores['new_prior']['ring_peak_change_mu']=-old
        self.assertFalse(reduction_screen(scores,.5,1e-5)['passed'])

    def test_existing_result_reused_only_when_bound_inputs_match(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory);source=out/'source.bin';figure=out/'comparison.png'
            source.write_bytes(b'fixture-image');figure.write_bytes(b'fixture-figure')
            request={'require_reduction':None,'contrast_floor':1e-5,'input_id':'fixture-v1'}
            result={'status':'comparison_completed','request':request,
                    'source_volumes':{'reference':{'path':str(source),'sha256':sha(source)}},
                    'outputs':{'comparison.png':sha(figure)},'scores':{},'normal_artifact_screen':None}
            (out/'report.json').write_text(json.dumps(result))
            self.assertEqual(validate_existing(out,request),result)
            with self.assertRaises(ValueError):
                validate_existing(out,{**request,'input_id':'changed'})
            source.write_bytes(b'changed-source')
            with self.assertRaises(ValueError):
                validate_existing(out,request)


if __name__=='__main__':
    unittest.main()
