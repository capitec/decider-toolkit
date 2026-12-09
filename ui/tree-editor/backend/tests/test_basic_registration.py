import asyncio

import pytest

from dsp_decikit.auth.providers.basic.router import basic_register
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
