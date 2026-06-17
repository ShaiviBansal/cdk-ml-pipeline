FROM public.ecr.aws/lambda/python:3.10

COPY requirements-lambda.txt .
RUN pip install --no-cache-dir -r requirements-lambda.txt

COPY lambda_handler.py model.pkl encoders.json feature_cols.json ${LAMBDA_TASK_ROOT}/

CMD ["lambda_handler.handler"]