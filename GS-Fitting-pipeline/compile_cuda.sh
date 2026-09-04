cd gsplat2d
python setup.py clean --all
rm -rf build/ dist *.egg-info
python setup.py build
pip install .
# python setup.py install --prefix=$CONDA_PREFIX
cd ..