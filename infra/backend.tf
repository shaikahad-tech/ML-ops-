terraform {
  backend "s3" {
    # Supply bucket, key, and region with -backend-config at init time so the
    # module does not hard-code an account-specific state location.
    encrypt      = true
    use_lockfile = true
  }
}
