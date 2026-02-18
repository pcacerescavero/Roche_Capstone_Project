FROM 763104351884.dkr.ecr.us-east-1.amazonaws.com/sklearn-training:1.2-1-cpu-py3

COPY requirements.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY retraining.py /opt/ml/code/retraining.py

ENV SAGEMAKER_PROGRAM retraining.py