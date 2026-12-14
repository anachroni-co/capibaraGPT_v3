"""Service bearer authentication for a private single-operator deployment."""
from secrets import compare_digest
from fastapi import HTTPException, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer


def require_token(token):
    if not isinstance(token, str) or len(token) < 32 or not token.isascii():
        raise ValueError("Configure a high-entropy ASCII service token (at least 32 characters)")
    scheme = HTTPBearer(auto_error=False)

    def verify(credentials: HTTPAuthorizationCredentials | None = Security(scheme)):
        if credentials is None or not compare_digest(credentials.credentials.encode(), token.encode()):
            raise HTTPException(401, "Authentication required",
                                headers={"WWW-Authenticate": "Bearer"})
    return verify
