"""Select a motion scheme inside the unchanged posterior loop in this process only."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    import run_posterior3d as posterior
    from motion_scheme_estimators import SplineSchemeEstimator
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--scheme',required=True,choices=['hash_mlp','akima_gd','bspline_rmsprop'])
    args,rest=parser.parse_known_args()
    if '--estimator' in rest: raise ValueError('The wrapper selects --estimator from --scheme.')
    out=Path(rest[rest.index('--out')+1])
    out.mkdir(parents=True,exist_ok=True)
    estimator='net' if args.scheme=='hash_mlp' else args.scheme
    original=posterior.make_estimator
    def factory(name,*a,**kw):
        if name in ['akima_gd','bspline_rmsprop']:
            return SplineSchemeEstimator(*a,scheme=name,**kw)
        return original(name,*a,**kw)
    class SchemeParser(argparse.ArgumentParser):
        def add_argument(self,*a,**kw):
            if '--estimator' in a:
                kw['choices']=[*kw['choices'],'akima_gd','bspline_rmsprop']
            return super().add_argument(*a,**kw)
    posterior.make_estimator=factory
    posterior.argparse=SimpleNamespace(ArgumentParser=SchemeParser)
    (out/'scheme.json').write_text(json.dumps(dict(scheme=args.scheme,estimator=estimator,
        spline_units='mm/degrees converted to common axis-angle radians',
        description='Same FM prior, projection MSE, views and image updates; adapted spline/optimizer scheme.'),indent=2))
    sys.argv=[str(ROOT/'scripts/run_posterior3d.py'),*rest,'--estimator',estimator]
    posterior.main()


if __name__=='__main__': main()
