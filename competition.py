import task

PUBLISHED_P2 = (
    "testp2",
    "task1-phase2-v1",
    "sha256:755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139",
)


PUBLISHED_ORDER = "4b079bc625aaba5fa61f0b3a25b65f82cc7bb728d1202433f7abe9802f9b1d35"


def check_published_ids(tag, sha, ids):
    """Compare the manifest against the ID sequence of the verified public release."""
    if ("testp2", tag, "sha256:" + sha) != PUBLISHED_P2 or (
        len(ids) != 1000 or task.id_digest(ids) != PUBLISHED_ORDER
    ):
        raise ValueError("Official phase 2 record count or ID order changed")
