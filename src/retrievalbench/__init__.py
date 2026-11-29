"""RetrievalBench: span-labelled evaluation of RAG retrieval configurations."""

import os
import platform

__version__ = "0.1.0"

# torch (libiomp5) and faiss (libomp) each ship an OpenMP runtime. On Intel Macs,
# running both multi-threaded in one process crashes inside torch's forward pass.
# One OpenMP thread avoids it; it must be set before either library is imported,
# which is why it lives here. An explicit OMP_NUM_THREADS from the user wins.
if platform.system() == "Darwin" and platform.machine() == "x86_64":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
