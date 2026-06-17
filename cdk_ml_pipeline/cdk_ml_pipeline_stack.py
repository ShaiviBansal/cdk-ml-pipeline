from aws_cdk import (
    Stack,
    Duration,
    RemovalPolicy,
    aws_s3 as s3,
    aws_s3_deployment as s3_deployment,
    aws_lambda as lambda_,
    aws_apigateway as apigateway,
)
from constructs import Construct


class CdkMlPipelineStack(Stack):

    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        model_artifacts_bucket = s3.Bucket(
            self, "ModelArtifactsBucket",
            removal_policy=RemovalPolicy.DESTROY,
            auto_delete_objects=True,
        )

        s3_deployment.BucketDeployment(
            self, "DeployModelArtifacts",
            sources=[s3_deployment.Source.asset("model_artifacts")],
            destination_bucket=model_artifacts_bucket,
            destination_key_prefix="model-artifacts/",
        )

        predict_fn = lambda_.DockerImageFunction(
            self, "AdultIncomePredictFn",
            code=lambda_.DockerImageCode.from_image_asset(directory="."),
            memory_size=1536,
            timeout=Duration.seconds(30),
        )

        api = apigateway.LambdaRestApi(
            self, "AdultIncomeApi",
            handler=predict_fn,
            proxy=True,
        )