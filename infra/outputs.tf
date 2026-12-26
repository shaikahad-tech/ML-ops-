output "s3_ml_artifacts" {
  description = "Name of the ML artifacts bucket."
  value       = aws_s3_bucket.ml_artifacts.bucket
}

output "s3_data" {
  description = "Name of the ML data bucket."
  value       = aws_s3_bucket.data.bucket
}

output "ecr_repository" {
  description = "URL of the API container registry repository."
  value       = aws_ecr_repository.api.repository_url
}

output "mlflow_db_endpoint" {
  description = "Private endpoint of the MLflow PostgreSQL instance."
  value       = aws_db_instance.mlflow.endpoint
}

output "redis_endpoint" {
  description = "Primary endpoint of the encrypted Redis replication group."
  value       = aws_elasticache_replication_group.redis.primary_endpoint_address
}

output "s3_gateway_endpoint_id" {
  description = "Gateway endpoint providing private-subnet S3 connectivity."
  value       = aws_vpc_endpoint.s3.id
}

output "vpc_id" {
  description = "ID of the private application VPC."
  value       = aws_vpc.main.id
}

output "private_subnet_ids" {
  description = "IDs of the private subnets used by RDS and Redis."
  value       = aws_subnet.private[*].id
}

output "db_subnet_group_name" {
  description = "Name of the DB subnet group."
  value       = aws_db_subnet_group.mlflow.name
}

output "db_security_group_id" {
  description = "ID of the MLflow database security group."
  value       = aws_security_group.mlflow_db.id
}

output "redis_security_group_id" {
  description = "ID of the Redis security group."
  value       = aws_security_group.redis.id
}
