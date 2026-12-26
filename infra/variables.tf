variable "aws_region" {
  type        = string
  default     = "us-east-1"
  description = "AWS region for the infrastructure and remote state."

  validation {
    condition     = can(regex("^[a-z]{2}(-[a-z]+)+-[0-9]$", var.aws_region))
    error_message = "aws_region must be a valid AWS region name."
  }
}

variable "project_name" {
  type        = string
  default     = "mlops-platform"
  description = "Lowercase project prefix used in resource names."

  validation {
    condition = (
      length(var.project_name) >= 3 &&
      length(var.project_name) <= 40 &&
      can(regex("^[a-z][a-z0-9-]*[a-z0-9]$", var.project_name)) &&
      !can(regex("--", var.project_name))
    )
    error_message = "project_name must be 3-40 lowercase letters, numbers, or single hyphens, start with a letter, and end with a letter or number."
  }
}

variable "environment" {
  type        = string
  default     = "production"
  description = "Environment suffix used in resource names."

  validation {
    condition = (
      length(var.environment) <= 20 &&
      can(regex("^[a-z0-9]([a-z0-9-]*[a-z0-9])?$", var.environment)) &&
      !can(regex("--", var.environment))
    )
    error_message = "environment must be at most 20 lowercase letters, numbers, or single hyphens and start and end with a letter or number."
  }
}

variable "vpc_cidr" {
  type        = string
  default     = "10.0.0.0/16"
  description = "IPv4 CIDR for the VPC; two private subnets are carved from it and must satisfy AWS subnet limits."

  validation {
    condition = (
      can(regex("^[0-9.]+/[0-9]+$", var.vpc_cidr)) &&
      can(cidrsubnet(var.vpc_cidr, 8, 0)) &&
      can(cidrsubnet(var.vpc_cidr, 8, 1)) &&
      tonumber(split("/", cidrsubnet(var.vpc_cidr, 8, 0))[1]) <= 28
    )
    error_message = "vpc_cidr must be a valid IPv4 CIDR large enough for two /24 subnets."
  }
}

variable "ecr_repository_name" {
  type        = string
  default     = "mlops-api"
  description = "ECR repository name shared with release scripts and deployment values."

  validation {
    condition     = can(regex("^[a-z0-9]+(?:[._/-][a-z0-9]+)*$", var.ecr_repository_name))
    error_message = "ecr_repository_name must be a valid ECR repository name."
  }
}

variable "redis_auth_token" {
  type        = string
  sensitive   = true
  description = "Redis AUTH token; supply through a secret manager at apply time."

  validation {
    condition     = length(var.redis_auth_token) >= 16 && length(var.redis_auth_token) <= 128
    error_message = "redis_auth_token must be between 16 and 128 characters."
  }
}

variable "mlflow_client_security_group_ids" {
  type        = list(string)
  description = "Existing security groups allowed to reach the private MLflow database and Redis; required for least-privilege access."

  validation {
    condition     = length(var.mlflow_client_security_group_ids) > 0 && alltrue([for id in var.mlflow_client_security_group_ids : can(regex("^sg-[A-Za-z0-9]+$", id))])
    error_message = "mlflow_client_security_group_ids must contain at least one valid security group ID."
  }
}

variable "mlflow_final_snapshot_identifier" {
  type        = string
  description = "Unique RDS final snapshot identifier; choose a new name for each deletion lifecycle."

  validation {
    condition     = can(regex("^[A-Za-z][A-Za-z0-9-]{0,255}$", var.mlflow_final_snapshot_identifier))
    error_message = "mlflow_final_snapshot_identifier must be a valid, unique RDS snapshot identifier."
  }
}

variable "mlflow_db_password" {
  type        = string
  sensitive   = true
  description = "Master password for the MLflow RDS instance; supply it at runtime and never commit it."

  validation {
    condition     = length(var.mlflow_db_password) >= 8 && length(var.mlflow_db_password) <= 128
    error_message = "mlflow_db_password must be between 8 and 128 characters."
  }
}
