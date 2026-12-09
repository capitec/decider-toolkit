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
