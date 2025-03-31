def get_stream(xdf, content_type):
    return next(
        (stream for stream in xdf["data"] if stream["info"]["type"] == [content_type]),
        None,
    )
