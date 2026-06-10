To get a virtual environment run
'''
    python -m venv .venv
'''
Use the following to activate 
'''
.venv2\Scripts\activate
'''
If the execution policies do not allow it use
 '''
 Set-ExecutionPolicy Unrestricted -Scope Process
 '''

For installing the abcvoting package for development and allow local editing

'''
    pip install -e .[dev]
'''