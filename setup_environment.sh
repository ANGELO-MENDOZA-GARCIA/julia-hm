#!/bin/bash
# setup_environment.sh
# Crea un entorno virtual de Python e instala dependencias.
# Opcionalmente instala paquetes de Julia.

set -e  # Detener si hay error

echo "=== Configurando entorno para Python ==="
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install numpy scikit-learn
echo "Entorno Python listo. Para activarlo: source venv/bin/activate"

# (Opcional) Instalar paquetes de Julia si está disponible
if command -v julia &> /dev/null; then
    echo "=== Instalando paquetes de Julia ==="
    julia -e 'using Pkg; Pkg.add(["CSV", "DataFrames"])'
    echo "Paquetes Julia instalados."
else
    echo "Julia no encontrado. Omitiendo instalación de paquetes Julia."
fi

echo "Configuración completada."