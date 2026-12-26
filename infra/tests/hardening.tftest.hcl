mock_provider "aws" {
  mock_data "aws_availability_zones" {
    defaults = {
      names = ["us-east-1a", "us-east-1b"]
    }
  }
}

variables {
  mlflow_client_security_group_ids = ["sg-0123456789abcdef0"]
  mlflow_final_snapshot_identifier = "ValidProductionSnapshot"
  redis_auth_token                 = "1234567890abcdef"
  mlflow_db_password               = "test-only-password"
}

run "valid_hardened_configuration" {
  command = plan

  variables {
    vpc_cidr = "10.0.0.0/16"
  }

  assert {
    condition     = aws_vpc_endpoint.s3.vpc_endpoint_type == "Gateway"
    error_message = "Private S3 access must use a gateway endpoint."
  }
}

run "rejects_subnets_below_aws_minimum" {
  command = plan

  variables {
    vpc_cidr = "10.0.0.0/24"
  }

  expect_failures = [var.vpc_cidr]
}

run "rejects_snapshot_identifier_starting_with_digit" {
  command = plan

  variables {
    mlflow_final_snapshot_identifier = "1InvalidSnapshot"
  }

  expect_failures = [var.mlflow_final_snapshot_identifier]
}

run "rejects_invalid_client_security_group" {
  command = plan

  variables {
    mlflow_client_security_group_ids = ["not-a-security-group"]
  }

  expect_failures = [var.mlflow_client_security_group_ids]
}
