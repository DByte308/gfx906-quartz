// DSpine triggers for Qwen's drafter switch: edit this table to add or remove them.
//
// The switch watches the text the model emits. When it ends with an entry's `open`
// string while decode is on MTP, decode moves to DSpine (at the next round boundary).
// DSpine then stays while its tok/s holds up (it leaves below QZ_SW_MARGIN x MTP's last
// measured rate over QZ_SW_WIN tokens, as without triggers). When the text after the
// open ends with the entry's `close` string while decode is on DSpine, decode goes back
// to MTP at once: put "" as the close to leave that to the rate alone. Matching is on the
// decoded bytes, so token boundaries do not matter; the first entry that matches wins,
// and until its close only that close counts (a ``` inside a written file does not end
// the file). Outside the triggers MTP probes DSpine rarely (QZ_SW_DSPROBE).
// QZ_SW_TRIGGERS=0 turns the table off (the rate rule: QZ_SW_PRIMARY / MARGIN / PROBE / WIN).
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
