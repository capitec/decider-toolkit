import asyncio
import sys

import pytest

from dsp_decikit.auth.models import TeamRole
from dsp_decikit.auth.providers.basic.router import basic_register
from dsp_decikit.auth.settings import TeamRoleMapping
from dsp_decikit.exceptions import UnauthorizedException
from dsp_decikit.settings import settings


@pytest.mark.parametrize("email", ["mallory@evilcapitec.com", "mallory@capitec.com.evil.org", "mallory@example.org"])
def test_an_address_outside_the_whitelisted_domains_is_refused(monkeypatch, email):
    monkeypatch.setattr(settings.auth.basic, "email_whitelist", ["capitec.com"])

    with pytest.raises(UnauthorizedException, match="Email domain not allowed"):
        asyncio.run(basic_register(email=email, password="pw-123456", name="N"))


@pytest.mark.parametrize("pattern", ["capitec.com", "@capitec.com", "Capitec.com"])
def test_an_address_in_a_whitelisted_domain_goes_on_to_register(monkeypatch, pattern):
    class Registering(Exception):
        pass

    async def find_user(email):
        raise Registering

    monkeypatch.setattr(settings.auth.basic, "email_whitelist", [pattern])
    monkeypatch.setattr("dsp_decikit.auth.authorization.find_user", find_user)
    with pytest.raises(Registering):
        asyncio.run(basic_register(email="ann@CAPITEC.com", password="pw-123456", name="N"))


async def no_user(email):
    return None


@pytest.mark.parametrize("whitelist", [[], ["capitec.com"]])
@pytest.mark.parametrize("email", ["capitec.com", "@capitec.com", ""])
def test_an_invalid_address_is_refused(monkeypatch, whitelist, email):
    monkeypatch.setattr(settings.auth.basic, "email_whitelist", whitelist)
    monkeypatch.setattr("dsp_decikit.auth.authorization.find_user", no_user)

    with pytest.raises(UnauthorizedException, match="Invalid email address"):
        asyncio.run(basic_register(email=email, password="pw-123456", name="N"))


@pytest.mark.parametrize("key", ["capitec.com", "Capitec.com"])
def test_a_new_user_gets_the_default_teams_of_their_domain_in_any_case(monkeypatch, key):
    granted = []

    async def update_user_and_get_session_with_team_roles(user_info, team_roles):
        granted.extend(team_roles)
        return "session", None

    monkeypatch.setattr(settings.auth.basic, "default_teams_by_domain",
                        {key: [TeamRoleMapping(team_name="capitec-team")]})
    monkeypatch.setattr("dsp_decikit.auth.authorization.find_user", no_user)
    monkeypatch.setattr(sys.modules[basic_register.__module__], "update_user_and_get_session_with_team_roles",
                        update_user_and_get_session_with_team_roles)

    asyncio.run(basic_register(email="Alice@CAPITEC.com", password="pw-123456", name="N"))

    assert granted == [("capitec-team", TeamRole.MEMBER)]
