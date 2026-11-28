// DSpine triggers for Qwen's drafter switch: edit this table to add or remove them.
//
// The switch watches the text the model emits. When it ends with an `open` string,
// decode moves to DSpine (at the next round boundary, ~6 ms) and stays there until the
// text after it ends with that entry's `close` string; then it goes back to MTP. Outside
// a region decode stays on MTP. Matching is on the decoded bytes, so token boundaries do
// not matter; the first entry that matches wins, and inside a region only its own close
// counts (a ``` inside a written file does not end the file).
// QZ_SW_TRIGGERS=0 turns the table off (the rate rule: QZ_SW_MARGIN / PROBE / WIN).
#pragma once

struct qz_trigger { const char * open; const char * close; };

static const qz_trigger QZ_DS_TRIGGERS[] = {
    // Qwen's XML tool calls: <tool_call><function=NAME><parameter=KEY>value</parameter>
    { "<parameter=content>", "</parameter>" },   // pi write: a whole file
    { "<parameter=edits>",   "</parameter>" },   // pi edit: old/new text, mostly copied from context
    { "<parameter=newText>", "</parameter>" },   // edit tools with separate old/new parameters
    { "<parameter=oldText>", "</parameter>" },
    { "```",                 "```" },            // a fenced code block in the answer or thinking
};
