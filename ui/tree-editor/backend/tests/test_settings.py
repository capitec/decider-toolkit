from dsp_decikit.settings import AppSettings


def test_overriding_one_cookie_field_keeps_the_other_defaults(monkeypatch):
    monkeypatch.setenv("DSP_AUTH__STATUS_COOKIE__SECURE", "false")
    monkeypatch.setenv("DSP_AUTH__COOKIE__SECURE", "false")
    auth = AppSettings().auth
    assert (auth.status_cookie.key, auth.status_cookie.httponly, auth.status_cookie.secure) == ("session_status", False, False)
    assert (auth.cookie.key, auth.cookie.httponly, auth.cookie.secure) == ("session_id", True, False)


def test_basic_registration_is_off_when_oidc_is_on_unless_enabled_explicitly(monkeypatch):
    oidc = '{"enabled": true, "providers": {"p": {"client_id": "c", "client_secret": "s", "authority": "http://idp"}}}'
    monkeypatch.setenv("DSP_AUTH__OIDC", oidc)
    assert AppSettings().auth.basic.registration_enabled is False

    monkeypatch.setenv("DSP_AUTH__BASIC", '{"enabled": true, "registration_enabled": true}')
    assert AppSettings().auth.basic.registration_enabled is True


def test_basic_registration_is_on_by_default_without_oidc():
    assert AppSettings().auth.basic.registration_enabled is True
