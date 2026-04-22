## Instalación y ejecución

### Python
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python logistic_regression.py
```
### Julia
```bash
julia -e 'using Pkg; Pkg.add(["CSV", "DataFrames"])'
julia logistic_regression.jl
```