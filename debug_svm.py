import joblib, inspect
from pathlib import Path

def main():
    p = Path('models/svm_model.pkl')
    print('exists:', p.exists())
    if not p.exists():
        return
    mdl = joblib.load(p)
    print('type:', type(mdl))
    for name in ['predict_proba','decision_function','predict','classes_']:
        print(name, hasattr(mdl, name))
    if hasattr(mdl, 'predict_proba'):
        print('predict_proba sig:', inspect.signature(mdl.predict_proba))
    if hasattr(mdl, 'decision_function'):
        print('decision_function sig:', inspect.signature(mdl.decision_function))
    print('repr:', repr(mdl)[:800])

if __name__ == '__main__':
    main()

