FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    TF_CPP_MIN_LOG_LEVEL=2

WORKDIR /opt/ramps

COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.1.2 \
 && pip install -r requirements.txt

COPY third_party/ third_party/
COPY fakesurfer_orig.nii.gz RAMP.py ./

ENTRYPOINT ["python", "/opt/ramps/RAMP.py"]
CMD ["-h"]
