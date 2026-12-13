package registry

import "embed"

//go:embed plugins/taggers/wd-swinv2 plugins/taggers/animetimm-eva02 plugins/taggers/joytag plugins/taggers/pixai-v1 plugins/taggers/wd-eva02-large-v3 plugins/taggers/camie-v2
var FS embed.FS

const TaggersDir = "plugins/taggers"

var Taggers = []string{"wd-swinv2", "animetimm-eva02", "joytag", "pixai-v1", "wd-eva02-large-v3", "camie-v2"}
