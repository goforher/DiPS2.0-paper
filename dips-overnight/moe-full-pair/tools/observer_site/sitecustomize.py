"""Enable only the explicitly requested full-pair observer; no algorithm changes."""
import os
if os.environ.get('DIPS_MODERN_OBSERVER_DIR'):
    from modern_observer import install
    install()
