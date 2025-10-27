
# Minimal placeholder for JWT/SSO hooks (not enforced by default)
from fastapi import Depends

def require_role(role: str):
    def dep():
        return True
    return dep
