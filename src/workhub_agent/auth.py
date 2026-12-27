import argparse
from datetime import UTC, datetime, timedelta

import jwt
from pydantic import BaseModel, ValidationError

ALGORITHM = "HS256"


class UserClaims(BaseModel):
    """Who is asking. What they may see is not in the token: it is resolved per question from
    Workhub's record-access grants (see `workhub_agent.data.access`). Other claims, such as the
    `permission` level older proxies still send, are ignored."""

    user_id: int
    company_id: int  # users.company_id; 0 when the user has none


class InvalidToken(Exception):
    pass


def decode_token(token: str, secret: str, *, require_exp: bool) -> UserClaims:
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=[ALGORITHM],
            options={"require": ["exp"] if require_exp else []},
        )
        return UserClaims.model_validate(payload)
    except (jwt.InvalidTokenError, ValidationError) as error:
        raise InvalidToken(str(error)) from error


def create_token(claims: UserClaims, secret: str, ttl: timedelta = timedelta(days=14)) -> str:
    payload = claims.model_dump(mode="json") | {"exp": datetime.now(UTC) + ttl}
    return jwt.encode(payload, secret, algorithm=ALGORITHM)


if __name__ == "__main__":
    from workhub_agent.settings import get_settings

    parser = argparse.ArgumentParser()
    parser.add_argument("--user", type=int, required=True)
    parser.add_argument("--company", type=int, default=1)

    args = parser.parse_args()
    claims = UserClaims(user_id=args.user, company_id=args.company)

    token = create_token(
        claims, get_settings().jwt_secret.get_secret_value(), ttl=timedelta(hours=2)
    )
    print(f"Signed: {token}")
    print(
        f"Decoded: {decode_token(token, secret=get_settings().jwt_secret.get_secret_value(), require_exp=True)}"
    )
