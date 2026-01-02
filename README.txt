------------------------------------
(0) How to start executing programs
------------------------------------
(a) First $ source modules_to_load.sh then 
(b) activate virtual environment $ source jax_env/bin/activate 
(c) $ python jax_1.py should work

(1) Remember to unset PYTHONPATH
So echo $PYTHONPATH should give empty string
(Now the command is in modules_to_load.sh which is sourced first)

(2) Installed cudnn/9.10.2.21 using pip install 
pip install --upgrade  nvidia-cudnn-cu12==9.10.2.21 
There is some problem with versions 9.8 i.e. versions >= 9.10 must be installed

(3) Also had to ml_dtypes to >=0.5 something
The default in our python is 0.4.1 something which is required by TensorFlow 
(that is why I had to unset PYTHONPATH so that it doesn't see the version 0.4.1)

(4) Also another library called ein-something (Einstein something)

 

Finally the program is working (login node, compute node both). 